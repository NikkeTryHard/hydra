"""JIT training, PrivQ, and validation step builders for BC training."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.cli.train_bc.config import build_rl_opt_config
from hydra3_tpu.cli.train_bc.loss import (
    actor_bc_microbatch_loss,
    privq_bc_microbatch_loss,
)
from hydra3_tpu.cli.train_bc.loss_common import (
    compute_global_denoms,
    compute_privq_denoms,
)
from hydra3_tpu.cli.train_bc.scan import (
    _can_hoist_bb,
    _reshape_batch_ga,
    _stack_bb,
    _unstack_bb,
    accumulate_bc_grads_scan,
)
from hydra3_tpu.cli.train_bc.types import (
    BcBatch,
    BcPrivqDeviceBatch,
    BcPrivqTrainState,
    BcTrainConfig,
    BcTrainState,
)
from hydra3_tpu.config import V72ModelConfig, payoff_vector, supports_vertical_vmem_backbone
from hydra3_tpu.model import ParamsDict
from hydra3_tpu.optim import optimizer_step
from hydra3_tpu.trainer import _backbone_s01_keys


def _ema_beta_bias_corrected(beta_cap: jax.Array, step_i32: jax.Array) -> jax.Array:
    """Compute cold-start bias-corrected EMA decay `min(beta_cap, (step + 1) / (step + 10))`."""
    step_f = step_i32.astype(jnp.float32)
    return jnp.minimum(beta_cap, (step_f + jnp.float32(1.0)) / (step_f + jnp.float32(10.0)))


def _update_ema_safe(
    ema_p: ParamsDict, new_p: ParamsDict, beta: jax.Array, nonfinite: jax.Array
) -> ParamsDict:
    one_m = jnp.float32(1.0) - beta
    return jax.tree.map(
        lambda e, m: jnp.where(nonfinite, e, beta * e + one_m * m),
        ema_p,
        new_p,
    )


def make_bc_train_step_fn(
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> Any:
    """Build single fused `@jax.jit(donate_argnums=(0,))` scan + optimizer + EMA BC step."""
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)
    rl_actor = build_rl_opt_config(bc_cfg, is_privq=False)
    rl_privq = build_rl_opt_config(bc_cfg, is_privq=True)
    ema_a_beta = jnp.float32(bc_cfg.ema_beta)
    ema_q_beta = jnp.float32(bc_cfg.privq_ema_beta)

    @jax.jit(donate_argnums=(0,))
    def _train_step(
        state: BcTrainState,
        batch: BcBatch,
        actor_lr: jax.Array | np.floating[Any],
        critic_lr: jax.Array | np.floating[Any],
        cur_ls: jax.Array | np.floating[Any] | None = None,
    ) -> tuple[BcTrainState, dict[str, jax.Array]]:
        ls_arg = None if cur_ls is None else jnp.asarray(cur_ls, dtype=jnp.float32)
        g_actor, g_privq, metrics = accumulate_bc_grads_scan(
            state.actor_params,
            state.privq_params,
            batch,
            actor_cfg,
            privq_cfg,
            bc_cfg,
            u4,
            kernel_ops=kernel_ops,
            label_smoothing=ls_arg,
        )

        new_ap, new_aopt, a_om = optimizer_step(
            state.actor_params,
            g_actor,
            state.actor_opt,
            actor_cfg,
            lr=jnp.asarray(actor_lr, dtype=jnp.float32),
            region_b_wd=float(bc_cfg.adam_wd),
            rl_cfg=rl_actor,
            muon_wd=float(bc_cfg.muon_wd),
        )
        a_beta_eff = _ema_beta_bias_corrected(ema_a_beta, new_aopt.step)
        new_aema = _update_ema_safe(state.actor_ema, new_ap, a_beta_eff, a_om.nonfinite)
        metrics["actor_gn"] = a_om.grad_norm_total
        metrics["actor_nf"] = a_om.nonfinite.astype(jnp.float32)

        if (
            bc_cfg.train_privq
            and privq_cfg is not None
            and state.privq_params is not None
            and state.privq_ema is not None
            and state.privq_opt is not None
            and g_privq is not None
        ):
            new_qp, new_qopt, q_om = optimizer_step(
                state.privq_params,
                g_privq,
                state.privq_opt,
                privq_cfg,
                lr=jnp.asarray(critic_lr, dtype=jnp.float32),
                region_b_wd=float(bc_cfg.critic_wd),
                rl_cfg=rl_privq,
                muon_wd=float(bc_cfg.critic_muon_wd),
            )
            q_beta_eff = _ema_beta_bias_corrected(ema_q_beta, new_qopt.step)
            new_qema = _update_ema_safe(state.privq_ema, new_qp, q_beta_eff, q_om.nonfinite)
            metrics["critic_gn"] = q_om.grad_norm_total
            metrics["critic_nf"] = q_om.nonfinite.astype(jnp.float32)
        else:
            new_qp = state.privq_params
            new_qema = state.privq_ema
            new_qopt = state.privq_opt
            metrics["critic_gn"] = jnp.float32(0.0)
            metrics["critic_nf"] = jnp.float32(0.0)

        new_state = BcTrainState(
            actor_params=new_ap,
            actor_ema=new_aema,
            actor_opt=new_aopt,
            privq_params=new_qp,
            privq_ema=new_qema,
            privq_opt=new_qopt,
        )
        return new_state, metrics

    return _train_step


def make_bc_privq_step_fn(
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> Any:
    """Build standalone fused `@jax.jit(donate_argnums=(0,))` dense compacted PrivQ BC step."""
    kops = kernel_ops or {}
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)
    rl_privq = build_rl_opt_config(bc_cfg, is_privq=True)
    ema_q_beta = jnp.float32(bc_cfg.privq_ema_beta)
    hoist_q = _can_hoist_bb(privq_cfg, kops)
    privq_bb_keys = frozenset(_backbone_s01_keys(privq_cfg)) if hoist_q else frozenset()

    @jax.jit(donate_argnums=(0,))
    def _privq_step(
        pq_state: BcPrivqTrainState,
        pq_batch: BcPrivqDeviceBatch,
        critic_lr: jax.Array | np.floating[Any],
    ) -> tuple[BcPrivqTrainState, dict[str, jax.Array]]:
        denoms = compute_privq_denoms(pq_batch)
        if hoist_q:
            sw_q = _stack_bb(pq_state.privq_params, privq_cfg, kops)
            nbb_q = {k: v for k, v in pq_state.privq_params.items() if k not in privq_bb_keys}

            def _q_loss_hoisted(
                sw_arg: Any, nbb_arg: ParamsDict
            ) -> tuple[jax.Array, dict[str, jax.Array]]:
                return privq_bc_microbatch_loss(
                    {**nbb_arg, "_stacked_backbone_w": sw_arg},
                    privq_cfg,
                    bc_cfg,
                    pq_batch,
                    u4,
                    denoms,
                    kernel_ops=kops,
                )

            (_, q_aux), (g_sw_q, g_nbb_q) = jax.value_and_grad(
                _q_loss_hoisted, argnums=(0, 1), has_aux=True
            )(sw_q, nbb_q)
            g_bb_q = _unstack_bb(
                jax.tree.map(lambda g: g.astype(jnp.float32), g_sw_q),
                privq_cfg,
                kops,
            )
            if len(g_bb_q) != len(privq_bb_keys):
                g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
            g_privq: ParamsDict = {
                **jax.tree.map(lambda g: g.astype(jnp.float32), g_nbb_q),
                **g_bb_q,
            }
        else:
            (_, q_aux), g_raw = jax.value_and_grad(
                lambda p: privq_bc_microbatch_loss(
                    p, privq_cfg, bc_cfg, pq_batch, u4, denoms, kernel_ops=kops
                ),
                has_aux=True,
            )(pq_state.privq_params)
            g_privq = jax.tree.map(lambda g: g.astype(jnp.float32), g_raw)

        new_qp, new_qopt, q_om = optimizer_step(
            pq_state.privq_params,
            g_privq,
            pq_state.privq_opt,
            privq_cfg,
            lr=jnp.asarray(critic_lr, dtype=jnp.float32),
            region_b_wd=float(bc_cfg.critic_wd),
            rl_cfg=rl_privq,
            muon_wd=float(bc_cfg.critic_muon_wd),
        )
        new_step = jnp.where(q_om.nonfinite, pq_state.step, pq_state.step + jnp.int32(1))
        pq_beta_eff = _ema_beta_bias_corrected(ema_q_beta, new_step)
        new_qema = _update_ema_safe(pq_state.privq_ema, new_qp, pq_beta_eff, q_om.nonfinite)

        q_w_tot = q_aux["sum_w_q"]
        inv_q_w = jnp.where(
            q_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(q_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        v_w_tot = q_aux["sum_w_v_seat"]
        inv_v_w = jnp.where(
            v_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(v_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        hlg_w_tot = q_aux["sum_hlg_w"]
        inv_hlg_w = jnp.where(
            hlg_w_tot > 0.0,
            jnp.float32(1.0) / jnp.maximum(hlg_w_tot, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        metrics: dict[str, jax.Array] = {
            "critic_loss": q_aux["critic_loss"],
            "q_ce": q_aux["sum_w_q_ce"] * inv_q_w,
            "q_mse": q_aux["sum_w_q_mse"] * inv_q_w,
            "v_ce": q_aux["sum_w_v_ce"] * inv_v_w,
            "v_hlg": q_aux["sum_w_hlg"] * inv_hlg_w,
            "crit_w_sum": v_w_tot,
            "critic_gn": q_om.grad_norm_total,
            "critic_nf": q_om.nonfinite.astype(jnp.float32),
        }
        new_pq_state = BcPrivqTrainState(
            step=new_step,
            privq_params=new_qp,
            privq_ema=new_qema,
            privq_opt=new_qopt,
        )
        return new_pq_state, metrics

    return _privq_step


def make_bc_eval_step_fn(
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig | None,
    bc_cfg: BcTrainConfig,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> Any:
    """Build fused `@jax.jit` validation step evaluating `actor_ema` + optional `privq_ema`."""
    kops = kernel_ops or {}
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)
    ga = int(bc_cfg.grad_accum)
    b_micro = int(bc_cfg.batch_size)
    rollout_mega = kops.get("rollout_mega_6l")
    can_pack_a = bool(
        rollout_mega is not None
        and hasattr(rollout_mega, "pack_weights")
        and supports_vertical_vmem_backbone(actor_cfg)
        and actor_cfg.enable_graph_bias
    )
    can_pack_q = bool(
        bc_cfg.train_privq
        and privq_cfg is not None
        and rollout_mega is not None
        and hasattr(rollout_mega, "pack_weights")
        and supports_vertical_vmem_backbone(privq_cfg)
        and privq_cfg.enable_graph_bias
    )
    eval_bc_cfg = dataclasses.replace(
        bc_cfg,
        label_smoothing=0.0,
        label_smoothing_end=-1.0,
        b1_weight=0.0,
        b2_weight=0.0,
        cand_target_weight=0.0,
        actor_rank4_weight=0.0,
        actor_hlgauss_weight=0.0,
    )

    @jax.jit
    def _eval_step(
        actor_ema: ParamsDict,
        privq_ema: ParamsDict | None,
        batch_flat: BcBatch,
    ) -> dict[str, jax.Array]:
        batch_ga = _reshape_batch_ga(batch_flat, ga, b_micro)
        denoms = compute_global_denoms(batch_ga, eval_bc_cfg)
        ap_eval = (
            {**actor_ema, "_stacked_rollout_w": rollout_mega.pack_weights(actor_ema, actor_cfg)}
            if can_pack_a
            else actor_ema
        )
        run_q = bool(bc_cfg.train_privq and privq_cfg is not None and privq_ema is not None)
        qp_eval = (
            {**privq_ema, "_stacked_rollout_w": rollout_mega.pack_weights(privq_ema, privq_cfg)}
            if (run_q and can_pack_q and privq_ema is not None and privq_cfg is not None)
            else privq_ema
        )

        def _body(_carry: None, mb: BcBatch) -> tuple[None, dict[str, jax.Array]]:
            _, a_aux = actor_bc_microbatch_loss(
                ap_eval, actor_cfg, eval_bc_cfg, mb, denoms, kernel_ops=kops
            )
            out_m: dict[str, jax.Array] = {
                "sum_w_ce_hard": a_aux["sum_w_ce_hard"],
                "sum_w_top1": a_aux["sum_w_top1"],
                "sum_w_top3": a_aux["sum_w_top3"],
                "sum_w_ent": a_aux["sum_w_ent"],
                "sum_w_pol": a_aux["sum_w_pol"],
            }
            if run_q and qp_eval is not None and privq_cfg is not None:
                _, q_aux = privq_bc_microbatch_loss(
                    qp_eval, privq_cfg, eval_bc_cfg, mb, u4, denoms, kernel_ops=kops
                )
                out_m["sum_w_q_ce"] = q_aux["sum_w_q_ce"]
                out_m["sum_w_q_mse"] = q_aux["sum_w_q_mse"]
                out_m["sum_w_q"] = q_aux["sum_w_q"]
                out_m["sum_w_v_ce"] = q_aux["sum_w_v_ce"]
                out_m["sum_w_v_seat"] = q_aux["sum_w_v_seat"]
                out_m["sum_w_hlg"] = q_aux["sum_w_hlg"]
                out_m["sum_hlg_w"] = q_aux["sum_hlg_w"]
            else:
                out_m["sum_w_q_ce"] = jnp.float32(0.0)
                out_m["sum_w_q_mse"] = jnp.float32(0.0)
                out_m["sum_w_q"] = jnp.float32(0.0)
                out_m["sum_w_v_ce"] = jnp.float32(0.0)
                out_m["sum_w_v_seat"] = jnp.float32(0.0)
                out_m["sum_w_hlg"] = jnp.float32(0.0)
                out_m["sum_hlg_w"] = jnp.float32(0.0)
            return None, out_m

        _, stack_m = lax.scan(_body, None, batch_ga)
        return {k: jnp.sum(v, axis=0) for k, v in stack_m.items()}

    return _eval_step
