"""Training state initialization and worker-count helpers for BC training."""

from __future__ import annotations

import argparse
import dataclasses
import os

import jax
import jax.numpy as jnp

from hydra3_tpu.cli.train_bc.io_utils import _resolve_git_sha
from hydra3_tpu.cli.train_bc.step import (
    make_bc_eval_step_fn,
    make_bc_privq_step_fn,
    make_bc_train_step_fn,
)
from hydra3_tpu.cli.train_bc.types import (
    BcPrivqTrainState,
    BcRuntimeComponents,
    BcTrainConfig,
    BcTrainState,
)
from hydra3_tpu.config import KernelBackend, V72ModelConfig, detect_tpu_kernel_config
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import ParamsDict
from hydra3_tpu.optim import OptState, init_opt_state
from hydra3_tpu.s3_symmetry import project_s3_equiv_params
from hydra3_tpu.safetensors_io import (
    ensure_cand_target_params,
    init_model_params,
    init_privq_from_actor,
    load_safetensors_params,
)


def init_bc_train_state(
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    *,
    seed: int,
    device: jax.Device,
    init_actor_path: str = "",
    init_privq_path: str = "",
    init_privq_from_actor_flag: bool = True,
) -> BcTrainState:
    """Initialize (or warm-start) Actor + optional inline PrivQCritic params, EMA, and opt state."""
    want_ct = bc_cfg.need_cand_target
    if init_actor_path:
        ap = load_safetensors_params(
            init_actor_path,
            actor_cfg,
            strict=True,
            include_cand_target_head=want_ct,
        )
        if want_ct:
            ap = ensure_cand_target_params(ap, actor_cfg)
    else:
        ap = init_model_params(
            actor_cfg,
            seed=int(seed),
            include_cand_target_head=want_ct,
            zero_init_v73=False,
        )
    if actor_cfg.enable_s3_equiv:
        ap = project_s3_equiv_params(ap)
    ap = jax.device_put(ap, device)
    ap_ema = jax.tree.map(lambda x: jnp.array(x, dtype=jnp.float32, copy=True), ap)

    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    a_opt = jax.device_put(
        init_opt_state(ap, actor_cfg, use_muon=use_muon, opt_mode=opt_mode),
        device,
    )

    qp: ParamsDict | None = None
    qp_ema: ParamsDict | None = None
    q_opt: OptState | None = None
    if bc_cfg.train_privq and privq_cfg is not None:
        if init_privq_path:
            qp = load_safetensors_params(init_privq_path, privq_cfg, strict=True)
        elif init_actor_path and init_privq_from_actor_flag:
            qp = init_privq_from_actor(ap, privq_cfg, actor_cfg=actor_cfg, seed=int(seed) + 1)
        else:
            qp = init_model_params(privq_cfg, seed=int(seed) + 1, zero_init_v73=False)
        if privq_cfg.enable_s3_equiv:
            qp = project_s3_equiv_params(qp)
        qp = jax.device_put(qp, device)
        qp_ema = jax.tree.map(lambda x: jnp.array(x, dtype=jnp.float32, copy=True), qp)
        q_opt = jax.device_put(
            init_opt_state(qp, privq_cfg, use_muon=use_muon, opt_mode=opt_mode),
            device,
        )

    return BcTrainState(
        actor_params=ap,
        actor_ema=ap_ema,
        actor_opt=a_opt,
        privq_params=qp,
        privq_ema=qp_ema,
        privq_opt=q_opt,
    )


def init_bc_privq_state(
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    seed: int,
    device: jax.Device,
    actor_params: ParamsDict | None = None,
    actor_cfg: V72ModelConfig | None = None,
    init_privq_path: str = "",
    init_privq_from_actor_flag: bool = True,
) -> BcPrivqTrainState:
    """Initialize (or warm-start) standalone compacted PrivQCritic params, EMA, and opt state."""
    if init_privq_path:
        qp = load_safetensors_params(init_privq_path, privq_cfg, strict=True)
    elif actor_params is not None and init_privq_from_actor_flag:
        qp = init_privq_from_actor(actor_params, privq_cfg, actor_cfg=actor_cfg, seed=int(seed) + 1)
    else:
        qp = init_model_params(privq_cfg, seed=int(seed) + 1, zero_init_v73=False)
    if privq_cfg.enable_s3_equiv:
        qp = project_s3_equiv_params(qp)
    qp = jax.device_put(qp, device)
    qp_ema = jax.tree.map(lambda x: jnp.array(x, dtype=jnp.float32, copy=True), qp)
    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    q_opt = jax.device_put(
        init_opt_state(qp, privq_cfg, use_muon=use_muon, opt_mode=opt_mode),
        device,
    )
    return BcPrivqTrainState(
        step=jax.device_put(jnp.int32(0), device),
        privq_params=qp,
        privq_ema=qp_ema,
        privq_opt=q_opt,
    )


def init_bc_runtime_components(
    args: argparse.Namespace,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
) -> BcRuntimeComponents:
    """Initialize device, kernels, training states, and JIT step functions for a BC run."""
    kcfg = detect_tpu_kernel_config(args.backend)
    backend: KernelBackend = kcfg.backend
    device = jax.devices()[0]
    git_sha = _resolve_git_sha()
    tr_ops, ro_ops = make_kernel_ops(backend, directed_graph_bias=actor_cfg.directed_graph_bias)

    eff_privq_bs = (
        int(args.privq_batch_size)
        if (
            bc_cfg.train_privq
            and bool(args.critic_subsample_kyoku)
            and int(args.privq_batch_size) > 0
        )
        else 0
    )
    compact_privq = eff_privq_bs > 0
    actor_bc_cfg = dataclasses.replace(bc_cfg, train_privq=False) if compact_privq else bc_cfg

    state = init_bc_train_state(
        actor_cfg,
        None if compact_privq else privq_cfg,
        actor_bc_cfg,
        seed=int(args.seed),
        device=device,
        init_actor_path=str(args.init_actor),
        init_privq_path="" if compact_privq else str(args.init_privq),
        init_privq_from_actor_flag=bool(args.init_privq_from_actor),
    )
    privq_state: BcPrivqTrainState | None = (
        init_bc_privq_state(
            privq_cfg,
            bc_cfg,
            seed=int(args.seed),
            device=device,
            actor_params=state.actor_params if args.init_actor else None,
            actor_cfg=actor_cfg,
            init_privq_path=str(args.init_privq),
            init_privq_from_actor_flag=bool(args.init_privq_from_actor),
        )
        if compact_privq
        else None
    )
    train_step_fn = make_bc_train_step_fn(
        actor_cfg,
        None if compact_privq else privq_cfg,
        actor_bc_cfg,
        kernel_ops=tr_ops,
    )
    privq_step_fn = (
        make_bc_privq_step_fn(privq_cfg, bc_cfg, kernel_ops=tr_ops) if compact_privq else None
    )
    eval_step_fn = make_bc_eval_step_fn(actor_cfg, privq_cfg, bc_cfg, kernel_ops=ro_ops)
    return BcRuntimeComponents(
        backend=backend,
        kcfg=kcfg,
        device=device,
        git_sha=git_sha,
        eff_privq_bs=eff_privq_bs,
        compact_privq=compact_privq,
        actor_bc_cfg=actor_bc_cfg,
        state=state,
        privq_state=privq_state,
        train_step_fn=train_step_fn,
        privq_step_fn=privq_step_fn,
        eval_step_fn=eval_step_fn,
    )


def _resolve_bc_worker_counts(
    rust_workers: int,
    encode_workers: int,
    *,
    cpu_count: int | None = None,
) -> tuple[int, int]:
    """Resolve BC host worker counts, auto-tuning when `<= 0` without oversubscribing PJRT."""
    n_cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 22)))
    reserve = 6 if n_cpus >= 16 else max(2, n_cpus // 4)
    budget = max(2, min(30, n_cpus - reserve))
    auto_rust = max(1, (budget * 6 + 8) // 16)
    auto_encode = max(1, budget - auto_rust)
    eff_rust = int(rust_workers) if int(rust_workers) > 0 else auto_rust
    eff_encode = int(encode_workers) if int(encode_workers) > 0 else auto_encode
    return max(1, eff_rust), max(1, eff_encode)
