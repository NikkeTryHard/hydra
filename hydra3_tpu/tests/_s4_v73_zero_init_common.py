from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")


os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path(".pixi/jax-cache-tpu-v1").resolve()))


os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")


os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")


_REPO_ROOT = Path(__file__).resolve().parents[2]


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
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params  # noqa: E402
from hydra3_tpu.model import (  # noqa: E402
    forward_model,
    privq_tql_attn_entropy_probe,
)
from hydra3_tpu.opd_buffer import OpdShardBuffer  # noqa: E402
from hydra3_tpu.optim import generation_schedule, init_opt_state, optimizer_step  # noqa: E402
from hydra3_tpu.rl_loss import (  # noqa: E402
    actor_minibatch_loss,
    opd_buffer_minibatch_loss,
    privq_minibatch_loss,
)
from hydra3_tpu.safetensors_io import (  # noqa: E402
    V73_WIRE_KEYS,
    compute_canary_logit_hash,
    count_params,
    ensure_v73_wire_params,
    expected_param_specs,
    init_model_params,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    save_opt_state_safetensors,
    save_safetensors_params,
)
from hydra3_tpu.tpu_buffers import (  # noqa: E402
    ContiguousCriticReplayRing,
    CriticReplayGroup,
    TerminalVerifiedRing,
)
from hydra3_tpu.trainer import (  # noqa: E402
    Hydra3TpuTrainer,
    boot_val_infer_params_to_dict,
    make_initial_train_state,
    pack_boot_val_infer_params,
)


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_cfg(*, is_priv_qcritic: bool = False, wire_version: int = 6) -> V72ModelConfig:
    return V72ModelConfig(
        width=128,
        ff_dim=256,
        heads=2,
        depth=2,
        rec_loops=1,
        is_priv_qcritic=is_priv_qcritic,
        wire_version=wire_version,
    )


def _pack_ev(kind: int, tile: int, actor: int, flags: int = 0) -> int:
    return (
        ((kind & 0xF) << 0) | ((tile & 0x3F) << 4) | ((actor & 0x3) << 10) | ((flags & 0xF) << 12)
    )


def _make_synthetic_batch(
    rng: np.random.Generator,
    B: int,
    max_events: int,
    *,
    ev_len_hi: int,
    ext_std: float = 1.0,
) -> dict[str, np.ndarray]:
    tok_pub = rng.normal(0.0, 0.5, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_priv_ex = rng.normal(0.0, 0.5, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    tok_ext = rng.normal(0.0, ext_std, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32)
    cand_feat = rng.normal(0.0, ext_std, size=(B, 32, CAND_FEAT_COLS_V73)).astype(np.float32)

    events = np.zeros((B, max_events), dtype=np.uint32)
    event_lens = rng.integers(8, ev_len_hi + 1, size=(B,), dtype=np.int32)
    for b in range(B):
        n_ev = int(event_lens[b])
        for t in range(n_ev):
            kind = int(rng.integers(1, 8))
            tile = int(rng.integers(0, 34))
            actor = int(rng.integers(0, 4))
            flags = int(rng.integers(0, 4))
            events[b, t] = np.uint32(_pack_ev(kind, tile, actor, flags))

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        # Slot 0: discard tile 5
        desc_bk[b, 0, 0] = 1
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = 5
        # Slot 1: Chi-L (pri=10, rf0=11, rf1=12)
        desc_bk[b, 1, 0] = 1
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Chi-M (pri=10, rf0=9, rf1=11)
        desc_bk[b, 2, 0] = 1
        desc_bk[b, 2, 1] = 4
        desc_bk[b, 2, 2] = 3
        desc_bk[b, 2, 3] = 10
        desc_bk[b, 2, 7] = 9
        desc_bk[b, 2, 8] = 11
        # Slot 3: Chi-R (pri=10, rf0=8, rf1=9)
        desc_bk[b, 3, 0] = 1
        desc_bk[b, 3, 1] = 4
        desc_bk[b, 3, 2] = 3
        desc_bk[b, 3, 3] = 10
        desc_bk[b, 3, 7] = 8
        desc_bk[b, 3, 8] = 9
        # Slot 4: Pon tile 20
        desc_bk[b, 4, 0] = 1
        desc_bk[b, 4, 1] = 5
        desc_bk[b, 4, 2] = 1
        desc_bk[b, 4, 3] = 20
        desc_bk[b, 4, 7] = 20
        desc_bk[b, 4, 8] = 20
        # Slot 5: Riichi discard tile 14
        desc_bk[b, 5, 0] = 1
        desc_bk[b, 5, 1] = 3
        desc_bk[b, 5, 2] = 0
        desc_bk[b, 5, 3] = 14
        desc_bk[b, 5, 6] = 1

    return {
        "tok_pub": tok_pub,
        "tok_priv_ex": tok_priv_ex,
        "tok_ext": tok_ext,
        "cand_feat": cand_feat,
        "events": events,
        "event_lens": event_lens,
        "desc_bk": desc_bk,
        "legal_counts": legal_counts,
    }


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


__all__ = [
    "CAND_FEAT_COLS_V73",
    "MAX_EVENTS_V72",
    "MAX_EVENTS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "V73_WIRE_KEYS",
    "WIRE_VERSION_V72",
    "WIRE_VERSION_V73",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "ContiguousCriticReplayRing",
    "CriticReplayGroup",
    "Hydra3TpuTrainer",
    "OpdShardBuffer",
    "Path",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_f32_to_bf16_u16",
    "_load_script_module",
    "_make_synthetic_batch",
    "_pack_ev",
    "_tiny_cfg",
    "actor_minibatch_loss",
    "boot_val_infer_params_to_dict",
    "compute_canary_logit_hash",
    "count_params",
    "ensure_v73_wire_params",
    "eval_infer_params_to_dict",
    "expected_param_specs",
    "forward_model",
    "generation_schedule",
    "importlib",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "load_opt_state_safetensors",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "make_initial_train_state",
    "np",
    "opd_buffer_minibatch_loss",
    "optimizer_step",
    "os",
    "pack_boot_val_infer_params",
    "pack_eval_infer_params",
    "payoff_vector",
    "privq_minibatch_loss",
    "privq_tql_attn_entropy_probe",
    "save_opt_state_safetensors",
    "save_safetensors_params",
    "sys",
    "tempfile",
]
