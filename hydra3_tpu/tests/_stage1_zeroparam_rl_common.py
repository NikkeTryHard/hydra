from __future__ import annotations

# ruff: noqa: E402
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_ROOT = Path(__file__).resolve().parents[1]
if str(_TPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_ROOT))

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.decoupled_hlgauss_nap import (
    DEFAULT_READOUT_KEYS,
    apply_nap_and_readout_cap_jax,
    apply_singular_clip_jax,
    extract_frob_norms_jax,
    safe_frob_norm_jax,
)
from hydra3_tpu.model import forward_model
from hydra3_tpu.rl_loss import actor_minibatch_loss, compute_semimdp_gae
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import Hydra3TpuTrainer, _aggregate_actor_aux_host


def _assert_raises_ve(fn: Any, *args: Any, match: str = "", **kwargs: Any) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError as exc:
        if match and match not in str(exc):
            raise AssertionError(f"Expected ValueError containing {match!r}, got {exc!r}") from exc
        return
    raise AssertionError(f"Expected ValueError from {getattr(fn, '__name__', repr(fn))}")


def _load_train_tpu_v72_module() -> Any:
    """Load `hydra3_tpu/scripts/train_tpu_v72.py` without executing `main()`."""
    mod_name = "train_tpu_v72_stage1_test"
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


def _tiny_actor_cfg() -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_stage1",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=False,
        logit_softcap=18.0,
    )


def _make_dense_batch(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    *,
    b_sz: int = 6,
    seed: int = 134,
    lc_vals: list[int] | None = None,
    hero_vals: list[bool] | None = None,
    target_ratios: list[float] | None = None,
    adv_vals: list[float] | None = None,
    alpha_q: float = 0.0,
    poison_invalid_old_lp: bool = False,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Construct a dense [B, 32] actor minibatch with exact chosen-action importance ratios."""
    rng = np.random.default_rng(seed)
    lcs = np.asarray(
        lc_vals if lc_vals is not None else [4, 5, 3, 4, 5, 1][:b_sz],
        dtype=np.int32,
    )
    hero = np.asarray(
        hero_vals if hero_vals is not None else [True] * b_sz,
        dtype=np.bool_,
    )
    tok = rng.normal(0.0, 0.35, (b_sz, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    ev = np.zeros((b_sz, 72), dtype=np.uint32)
    el = np.ones((b_sz,), dtype=np.int32)
    desc_bk = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    q_priv = np.zeros((b_sz, 32), dtype=np.float32)
    chosen = np.zeros((b_sz,), dtype=np.int32)

    for b in range(b_sz):
        lc = int(lcs[b])
        for k in range(lc):
            desc_bk[b, k, 0] = 1
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = (b * 3 + k) % 34
        if lc > 0:
            q_priv[b, :lc] = rng.normal(0.0, 0.3, size=(lc,)).astype(np.float32)
            chosen[b] = int(b % lc)

    out_cur = forward_model(
        params,
        cfg,
        jnp.asarray(tok, dtype=jnp.bfloat16),
        events_u32=jnp.asarray(ev),
        event_lens=jnp.asarray(el),
        desc_bk=jnp.asarray(desc_bk),
        legal_counts=jnp.asarray(lcs),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out_cur.action_logits is not None
    cur_logits = np.asarray(out_cur.action_logits, dtype=np.float32)
    old_lp = np.full((b_sz, 32), -np.inf if poison_invalid_old_lp else -1.0e30, dtype=np.float32)
    cur_lp_chosen = np.zeros((b_sz,), dtype=np.float32)

    for b in range(b_sz):
        lc = int(lcs[b])
        if lc <= 0:
            continue
        z = cur_logits[b, :lc]
        z_shift = z - np.max(z)
        cur_lp = z_shift - np.log(np.sum(np.exp(z_shift)))
        ch = int(chosen[b])
        cur_lp_chosen[b] = float(cur_lp[ch])
        if target_ratios is None:
            old_lp[b, :lc] = cur_lp
        else:
            r_tgt = float(target_ratios[b])
            p_cur = np.exp(cur_lp)
            p_old = np.copy(p_cur)
            p_ch_old = min(max(float(p_cur[ch]) / r_tgt, 1.0e-5), 1.0 - 1.0e-5)
            if lc == 1:
                p_old[0] = 1.0
            else:
                rem_cur = max(1.0 - float(p_cur[ch]), 1.0e-8)
                scale_rem = (1.0 - p_ch_old) / rem_cur
                for k in range(lc):
                    p_old[k] = p_ch_old if k == ch else max(float(p_cur[k]) * scale_rem, 1.0e-7)
                p_old /= np.sum(p_old)
            old_lp[b, :lc] = np.log(p_old).astype(np.float32)

    adv_td = (
        np.asarray(adv_vals, dtype=np.float32)
        if adv_vals is not None
        else rng.normal(0.0, 0.8, size=(b_sz,)).astype(np.float32)
    )
    batch = {
        "tokens_bf16": jnp.asarray(tok, dtype=jnp.bfloat16),
        "events_u32": jnp.asarray(ev),
        "event_lens": jnp.asarray(el),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs),
        "chosen_local": jnp.asarray(chosen),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(old_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(adv_td),
        "hero_mask": jnp.asarray(hero),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.ones((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(alpha_q),
        "ent_scale": jnp.float32(0.0),
        "skip_actor_value_head": True,
    }
    return batch, cur_logits, cur_lp_chosen


def _dense_to_ragged(batch: dict[str, Any]) -> dict[str, Any]:
    desc_bk = np.asarray(batch["desc_bk"])
    lcs = np.asarray(batch["legal_counts"], dtype=np.int32)
    ch_local = np.asarray(batch["chosen_local"], dtype=np.int32)
    old_bk = np.asarray(batch["old_logp"])
    ema_bk = np.asarray(batch["ema_logp"])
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
            ema_flat[cur : cur + lc] = ema_bk[b, :lc]
            q_flat[cur : cur + lc] = q_bk[b, :lc]
            ch_flat[b] = cur + int(ch_local[b])
            cur += lc
    rag = dict(batch)
    rag.pop("desc_bk")
    rag.pop("chosen_local")
    rag["desc_i8"] = jnp.asarray(desc_i8)
    rag["cand_game_id"] = jnp.asarray(gid)
    rag["chosen_flat"] = jnp.asarray(ch_flat)
    rag["old_logp"] = jnp.asarray(old_flat)
    rag["ema_logp"] = jnp.asarray(ema_flat)
    rag["q_priv"] = jnp.asarray(q_flat)
    return rag


__all__ = [
    "DEFAULT_READOUT_KEYS",
    "PUBLIC_WIRE_WIDTH",
    "_REPO_ROOT",
    "_TPU_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_aggregate_actor_aux_host",
    "_assert_raises_ve",
    "_dense_to_ragged",
    "_load_train_tpu_v72_module",
    "_make_dense_batch",
    "_tiny_actor_cfg",
    "actor_minibatch_loss",
    "apply_nap_and_readout_cap_jax",
    "apply_singular_clip_jax",
    "compute_semimdp_gae",
    "extract_frob_norms_jax",
    "forward_model",
    "importlib",
    "init_model_params",
    "jax",
    "jnp",
    "math",
    "np",
    "os",
    "safe_frob_norm_jax",
    "sys",
]
