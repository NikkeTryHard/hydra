from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.eval_tpu import (
    _EVAL_WARMED_KEYS,
    _get_dual_greedy_step_part_packed_fn,
    _select_greedy_with_opt_agari_cert,
    compact_partition_sizes,
    compact_tail_partition_sizes,
    evaluate_h2h_tpu,
    warmup_eval_jits,
)
from hydra3_tpu.ext.eval_ext_tpu import _select_v72_greedy_action
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import _f32, forward_model
from hydra3_tpu.optim import init_opt_state, optimizer_step
from hydra3_tpu.rl_loss import (
    privq_fork_pair_loss,
    privq_minibatch_loss,
    privq_tv_loss,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import CriticReplayGroup
from hydra3_tpu.trainer import (
    BootRawPacket,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    PartitionedLeagueStep,
    RolloutRawStep,
    StepOutcome,
    _put_part_league_step,
    make_initial_train_state,
)
from jax import export, lax
from jax._src import mesh as jax_mesh

_REPO_ROOT = Path(__file__).resolve().parents[2]


_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"


_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _extract_balanced_block(text: str, open_pos: int) -> tuple[str, int]:
    """Return `(block_str, end_idx)` for `{ ... }` starting at `open_pos`."""
    depth = 0
    for i in range(open_pos, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_pos : i + 1], i + 1
    return text[open_pos:], len(text)


def _extract_balanced_regions(mlir: str, anchor: str) -> list[str]:
    """Extract all full StableHLO ops starting at `anchor` (including multi-region `cond/do` & `case`)."""
    regions: list[str] = []
    pos = 0
    while True:
        idx = mlir.find(anchor, pos)
        if idx < 0:
            break
        b0 = mlir.find("{", idx)
        if b0 < 0:
            break
        _, end = _extract_balanced_block(mlir, b0)
        # Follow chained regions like `cond { ... } do { ... }` or `stablehlo.case ({ ... }, { ... })`
        while True:
            tail = mlir[end : end + 16]
            m = re.match(r"[\s,)]*(?:do)?\s*\{", tail)
            if not m:
                break
            next_open = end + m.end() - 1
            _, end = _extract_balanced_block(mlir, next_open)
        regions.append(mlir[idx:end])
        pos = end
    return regions


def _extract_func_body(mlir: str, func_name: str) -> str:
    """Extract the full `func.func private @<func_name>(...) { ... }` definition from MLIR."""
    anchor = f"func.func private @{func_name}("
    idx = mlir.find(anchor)
    assert idx >= 0, f"Function @{func_name} not found in MLIR"
    b0 = mlir.find("{", idx)
    block, _ = _extract_balanced_block(mlir, b0)
    return mlir[idx:b0] + block


def _make_tpu_v6e_mesh():
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    return jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )


def _make_prod_14m_trainer_and_shapes():
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=2560,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=64,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=4,
        critic_replay_passes=3,
        frozen_league_frac=0.25,
        fork_max_count=256,
        fork_horizon=16,
        fork_waves=8,
        fork_pair_weight=1.0,
        tv_critic_slots=4,
        tv_critic_cap=16384,
        tv_batch_size=2048,
        tv_min_fill=2048,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=False)
    trainer = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=4,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        seed=91000,
        auto_warmup_compile=False,
    )
    ap = init_model_params(a_cfg, seed=1)
    qp = init_model_params(q_cfg, seed=2)
    a_opt = init_opt_state(ap, a_cfg)
    q_opt = init_opt_state(qp, q_cfg)
    mega = ro_ops["rollout_mega_6l"]
    a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
    q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    shapes = {
        "a_cfg": a_cfg,
        "q_cfg": q_cfg,
        "ro_ops": ro_ops,
        "ap_s": _tsds(ap),
        "qp_s": _tsds(qp),
        "aopt_s": _tsds(a_opt),
        "qopt_s": _tsds(q_opt),
        "aro_s": {**_tsds(ap), "_stacked_rollout_w": _tsds(a_sw)},
        "qro_s": {**_tsds(qp), "_stacked_rollout_w": _tsds(q_sw)},
        "rk_s": jax.ShapeDtypeStruct((), jax.random.key(0).dtype),
        "sf32": _s((), jnp.float32),
        "si32": _s((), jnp.int32),
        "sbool": _s((), jnp.bool_),
        "_s": _s,
    }
    return trainer, shapes


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_EVAL_WARMED_KEYS",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "BootRawPacket",
    "CriticReplayGroup",
    "Hydra3TpuTrainer",
    "PackedRolloutGroup",
    "PartitionedLeagueStep",
    "Path",
    "RolloutRawStep",
    "StepOutcome",
    "V72ModelConfig",
    "V72RlConfig",
    "_extract_balanced_block",
    "_extract_balanced_regions",
    "_extract_func_body",
    "_f32",
    "_get_dual_greedy_step_part_packed_fn",
    "_make_prod_14m_trainer_and_shapes",
    "_make_tpu_v6e_mesh",
    "_max_abs",
    "_put_part_league_step",
    "_select_greedy_with_opt_agari_cert",
    "_select_v72_greedy_action",
    "compact_partition_sizes",
    "compact_tail_partition_sizes",
    "evaluate_h2h_tpu",
    "export",
    "forward_model",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "logging",
    "make_initial_train_state",
    "make_kernel_ops",
    "mext",
    "np",
    "optimizer_step",
    "os",
    "privq_fork_pair_loss",
    "privq_minibatch_loss",
    "privq_tv_loss",
    "re",
    "sys",
    "warmup_eval_jits",
]
