from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


_REPO_ROOT = Path(__file__).resolve().parents[2]


_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"


if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    READOUT_MODE_EDIT,
    READOUT_MODE_PER_TILE,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
)
from hydra3_tpu.model import _select_event_gru_fused_40_op, forward_model  # noqa: E402
from hydra3_tpu.optim import (  # noqa: E402
    _ADAMW_PACK_MAX_ELEMS,
    _apply_nap_w_out_cap,
    _cautious_adamw_tensor,
    init_opt_state,
    optimizer_step,
    recover_gpa_primal_x,
)
from hydra3_tpu.rl_loss import actor_minibatch_loss, compute_vr2_trace_and_gram  # noqa: E402
from hydra3_tpu.safetensors_io import (  # noqa: E402
    init_model_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.search_opd_tpu import (  # noqa: E402
    DESC_COL_DRAWN_DISCARD,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    _merge_twin_logits,
    _pairwise_discard_twins,
    _same_tile_discard_twin_mask,
    make_stage1_privq_broadcast_fn,
)
from hydra3_tpu.trainer import Hydra3TpuTrainer, eval_ema_warmup_beta  # noqa: E402


def _load_script(script_name: str) -> Any:
    path = _TPU_PKG_ROOT / "scripts" / f"{script_name}.py"
    spec = importlib.util.spec_from_file_location(f"_w14_{script_name}", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


es_mod: Any = _load_script("eval_search_tpu")


bc_mod: Any = _load_script("train_bc_tpu_v72")


rl_mod: Any = _load_script("train_tpu_v72")


def _tiny_cfgs(
    *, retro: bool = False, critic_perm24: bool = False
) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        preset="5m_clean",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        retro_event_pool=retro,
    )
    q_cfg = V72ModelConfig(
        preset="5m_clean",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        critic_perm24=critic_perm24,
        retro_event_pool=retro,
    )
    return a_cfg, q_cfg


class _DummyEgOp:
    def __init__(
        self,
        out_39: jax.Array,
        out_40: jax.Array,
        calls: dict[str, int],
        tag: str,
        *,
        retro_event_pool: bool,
        retro: Any = None,
    ) -> None:
        self._out_39 = out_39
        self._out_40 = out_40
        self._calls = calls
        self._tag = tag
        self.retro_event_pool = retro_event_pool
        if retro is not None:
            self.retro = retro

    def __call__(self, *_args: Any) -> jax.Array:
        self._calls[self._tag] += 1
        return self._out_39

    def padded_40(self, *_args: Any) -> jax.Array:
        self._calls[self._tag] += 1
        return self._out_40


__all__ = [
    "DESC_COL_DRAWN_DISCARD",
    "DESC_COL_KIND",
    "DESC_COL_PRIMARY_FACE",
    "DESC_COL_PRIMARY_RED",
    "KIND_DISCARD",
    "KIND_RIICHI_DISCARD",
    "READOUT_MODE_EDIT",
    "READOUT_MODE_PER_TILE",
    "_ADAMW_PACK_MAX_ELEMS",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_DummyEgOp",
    "_apply_nap_w_out_cap",
    "_cautious_adamw_tensor",
    "_load_script",
    "_merge_twin_logits",
    "_pairwise_discard_twins",
    "_same_tile_discard_twin_mask",
    "_select_event_gru_fused_40_op",
    "_tiny_cfgs",
    "actor_minibatch_loss",
    "argparse",
    "bc_mod",
    "compute_vr2_trace_and_gram",
    "dataclasses",
    "es_mod",
    "eval_ema_warmup_beta",
    "forward_model",
    "importlib",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "make_stage1_privq_broadcast_fn",
    "np",
    "optimizer_step",
    "os",
    "params_to_numpy_f32",
    "recover_gpa_primal_x",
    "rl_mod",
    "save_safetensors_numpy",
    "sys",
    "tempfile",
]
