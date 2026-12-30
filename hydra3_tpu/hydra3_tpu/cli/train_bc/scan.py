"""Exact gradient accumulation across microbatch scans for BC training."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.cli.train_bc.loss import (
    actor_bc_microbatch_loss,
    privq_bc_microbatch_loss,
)
from hydra3_tpu.cli.train_bc.loss_common import compute_global_denoms
from hydra3_tpu.cli.train_bc.types import BcBatch, BcTrainConfig
from hydra3_tpu.config import V72ModelConfig, supports_vertical_vmem_backbone
from hydra3_tpu.model import ParamsDict, _fn_accepts_kwarg
from hydra3_tpu.trainer import _backbone_s01_keys


def _reshape_batch_ga(batch: BcBatch, grad_accum: int, batch_size: int) -> BcBatch:
    """Reshape `[grad_accum * B_micro, ...]` device batch to `[grad_accum, B_micro, ...]` on TPU."""

    def _r(x: jax.Array | None) -> jax.Array | None:
        if x is None:
            return None
        return x.reshape((grad_accum, batch_size, *x.shape[1:]))

    return BcBatch(*(_r(field) for field in batch))


def _can_hoist_bb(cfg: V72ModelConfig, kops: dict[str, Any]) -> bool:
    bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")
    return bool(
        bb_vert_op is not None
        and hasattr(bb_vert_op, "stack_weights")
        and hasattr(bb_vert_op, "unstack_dweights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )


def _stack_bb(params: ParamsDict, cfg: V72ModelConfig, kops: dict[str, Any]) -> Any:
    bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")
    assert bb_vert_op is not None
    if _fn_accepts_kwarg(bb_vert_op.stack_weights, "cfg"):
        return bb_vert_op.stack_weights(params, cfg=cfg)
    return bb_vert_op.stack_weights(params)


def _unstack_bb(dw_stacked: Any, cfg: V72ModelConfig, kops: dict[str, Any]) -> ParamsDict:
    bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")
    assert bb_vert_op is not None
    if _fn_accepts_kwarg(bb_vert_op.unstack_dweights, "cfg"):
        return bb_vert_op.unstack_dweights(dw_stacked, cfg=cfg)
    return bb_vert_op.unstack_dweights(dw_stacked)


def accumulate_bc_grads_scan(
    actor_params: ParamsDict,
    privq_params: ParamsDict | None,
    batch_flat: BcBatch,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    u4: jax.Array,
    *,
    kernel_ops: dict[str, Any] | None = None,
    label_smoothing: jax.Array | float | None = None,
) -> tuple[ParamsDict, ParamsDict | None, dict[str, jax.Array]]:
    """Accumulate exact FP32 gradients across `grad_accum` microbatches via `jax.lax.scan`.

    Hoists vertical-VMEM backbone weight stacking/unstacking ONCE outside `lax.scan` on TPU
    so `grad_accum` microsteps incur zero repeated weight transposes or graph-bias expands.
    """
    kops = kernel_ops or {}
    ga = int(bc_cfg.grad_accum)
    b_micro = int(bc_cfg.batch_size)
    batch_ga = _reshape_batch_ga(batch_flat, ga, b_micro)
    denoms = compute_global_denoms(batch_ga, bc_cfg)

    hoist_a = _can_hoist_bb(actor_cfg, kops)
    actor_bb_keys = frozenset(_backbone_s01_keys(actor_cfg)) if hoist_a else frozenset()
    if hoist_a:
        sw_a = _stack_bb(actor_params, actor_cfg, kops)
        nbb_a = {k: v for k, v in actor_params.items() if k not in actor_bb_keys}
        a_init: Any = (
            jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), sw_a),
            jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), nbb_a),
        )
    else:
        sw_a = None
        nbb_a = None
        a_init = jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), actor_params)

    run_q = bool(bc_cfg.train_privq and privq_params is not None and privq_cfg is not None)
    hoist_q = bool(run_q and privq_cfg is not None and _can_hoist_bb(privq_cfg, kops))
    privq_bb_keys = (
        frozenset(_backbone_s01_keys(privq_cfg))
        if (hoist_q and privq_cfg is not None)
        else frozenset()
    )
    if run_q:
        assert privq_params is not None and privq_cfg is not None
        if hoist_q:
            sw_q = _stack_bb(privq_params, privq_cfg, kops)
            nbb_q = {k: v for k, v in privq_params.items() if k not in privq_bb_keys}
            q_init: Any = (
                jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), sw_q),
                jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), nbb_q),
            )
        else:
            sw_q = None
            nbb_q = None
            q_init = jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), privq_params)
    else:
        sw_q = None
        nbb_q = None
        q_init = None

    def _scan_body(carry: tuple[Any, Any], mb: BcBatch) -> tuple[tuple[Any, Any], dict[str, Any]]:
        g_a_acc, g_q_acc = carry
        if hoist_a:
            assert nbb_a is not None

            def _a_loss_hoisted(
                sw_arg: Any, nbb_arg: ParamsDict
            ) -> tuple[jax.Array, dict[str, jax.Array]]:
                return actor_bc_microbatch_loss(
                    {**nbb_arg, "_stacked_backbone_w": sw_arg},
                    actor_cfg,
                    bc_cfg,
                    mb,
                    denoms,
                    kernel_ops=kops,
                    label_smoothing=label_smoothing,
                )

            (_, a_aux), (g_sw_a, g_nbb_a) = jax.value_and_grad(
                _a_loss_hoisted, argnums=(0, 1), has_aux=True
            )(sw_a, nbb_a)
            g_a_new: Any = (
                jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_a_acc[0], g_sw_a),
                jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_a_acc[1], g_nbb_a),
            )
        else:
            (_, a_aux), g_a = jax.value_and_grad(
                lambda p: actor_bc_microbatch_loss(
                    p,
                    actor_cfg,
                    bc_cfg,
                    mb,
                    denoms,
                    kernel_ops=kops,
                    label_smoothing=label_smoothing,
                ),
                has_aux=True,
            )(actor_params)
            g_a_new = jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_a_acc, g_a)

        if run_q:
            assert privq_params is not None and privq_cfg is not None
            if hoist_q:
                assert nbb_q is not None

                def _q_loss_hoisted(
                    sw_arg: Any, nbb_arg: ParamsDict
                ) -> tuple[jax.Array, dict[str, jax.Array]]:
                    return privq_bc_microbatch_loss(
                        {**nbb_arg, "_stacked_backbone_w": sw_arg},
                        privq_cfg,
                        bc_cfg,
                        mb,
                        u4,
                        denoms,
                        kernel_ops=kops,
                    )

                (_, q_aux), (g_sw_q, g_nbb_q) = jax.value_and_grad(
                    _q_loss_hoisted, argnums=(0, 1), has_aux=True
                )(sw_q, nbb_q)
                g_q_new: Any = (
                    jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_q_acc[0], g_sw_q),
                    jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_q_acc[1], g_nbb_q),
                )
            else:
                (_, q_aux), g_q = jax.value_and_grad(
                    lambda p: privq_bc_microbatch_loss(
                        p, privq_cfg, bc_cfg, mb, u4, denoms, kernel_ops=kops
                    ),
                    has_aux=True,
                )(privq_params)
                g_q_new = jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), g_q_acc, g_q)
            step_aux = {**a_aux, **q_aux}
        else:
            g_q_new = None
            step_aux = a_aux

        return (g_a_new, g_q_new), step_aux

    (g_a_final, g_q_final), aux_stack = lax.scan(_scan_body, (a_init, q_init), batch_ga)

    if hoist_a:
        g_bb_a = _unstack_bb(g_a_final[0], actor_cfg, kops)
        if len(g_bb_a) != len(actor_bb_keys):
            g_bb_a = {k: g_bb_a[k] for k in actor_bb_keys}
        g_actor: ParamsDict = {**g_a_final[1], **g_bb_a}
    else:
        g_actor = g_a_final

    g_privq: ParamsDict | None
    if run_q:
        assert privq_cfg is not None
        if hoist_q:
            g_bb_q = _unstack_bb(g_q_final[0], privq_cfg, kops)
            if len(g_bb_q) != len(privq_bb_keys):
                g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
            g_privq = {**g_q_final[1], **g_bb_q}
        else:
            g_privq = g_q_final
    else:
        g_privq = None

    # Aggregate exact global metrics from per-microbatch sums
    pol_w_tot = jnp.sum(aux_stack["sum_w_pol"])
    inv_pol_w = jnp.where(
        pol_w_tot > 0.0,
        jnp.float32(1.0) / jnp.maximum(pol_w_tot, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    metrics: dict[str, jax.Array] = {
        "actor_loss": jnp.sum(aux_stack["actor_loss"]),
        "ce": jnp.sum(aux_stack["sum_w_ce_hard"]) * inv_pol_w,
        "smooth_ce": jnp.sum(aux_stack["sum_w_ce_smooth"]) * inv_pol_w,
        "top1": jnp.sum(aux_stack["sum_w_top1"]) * inv_pol_w,
        "top3": jnp.sum(aux_stack["sum_w_top3"]) * inv_pol_w,
        "ent": jnp.sum(aux_stack["sum_w_ent"]) * inv_pol_w,
        "b1": jnp.sum(aux_stack["l_b1"]),
        "b2": jnp.sum(aux_stack["l_b2"]),
        "cand_target": jnp.sum(aux_stack["l_cand_target"]),
        "pol_w_sum": pol_w_tot,
    }
    if run_q:
        q_w_tot = jnp.sum(aux_stack["sum_w_q"])
        inv_q_w = jnp.where(
            q_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(q_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        v_w_tot = jnp.sum(aux_stack["sum_w_v_seat"])
        inv_v_w = jnp.where(
            v_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(v_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        hlg_w_tot = jnp.sum(aux_stack["sum_hlg_w"])
        inv_hlg_w = jnp.where(
            hlg_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(hlg_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        metrics["critic_loss"] = jnp.sum(aux_stack["critic_loss"])
        metrics["q_ce"] = jnp.sum(aux_stack["sum_w_q_ce"]) * inv_q_w
        metrics["q_mse"] = jnp.sum(aux_stack["sum_w_q_mse"]) * inv_q_w
        metrics["v_ce"] = jnp.sum(aux_stack["sum_w_v_ce"]) * inv_v_w
        metrics["v_hlg"] = jnp.sum(aux_stack["sum_w_hlg"]) * inv_hlg_w
        metrics["crit_w_sum"] = v_w_tot
    else:
        metrics["critic_loss"] = jnp.float32(0.0)
        metrics["q_ce"] = jnp.float32(0.0)
        metrics["q_mse"] = jnp.float32(0.0)
        metrics["v_ce"] = jnp.float32(0.0)
        metrics["v_hlg"] = jnp.float32(0.0)
        metrics["crit_w_sum"] = jnp.float32(0.0)

    return g_actor, g_privq, metrics
