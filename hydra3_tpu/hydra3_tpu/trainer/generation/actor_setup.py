from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ...model import ParamsDict
from ..league_metrics_helpers import _put_one
from .state import GenerationState


def setup_actor_update(self, ctx: GenerationState) -> None:
    ctx.t_act0 = time.perf_counter()
    ctx.actor_p = ctx.state.actor
    ctx.actor_opt = ctx.state.actor_opt
    ctx.actor_aux_steps = []
    ctx.opd_buf_aux = {}
    ctx.opd_buf_tel = {}
    ctx.t_opd_buf_s = 0.0
    ctx.actor_gns = []
    ctx.actor_gnas = []
    ctx.actor_gnbs = []
    ctx.actor_nfs = []
    ctx.ep0_init_kl = self._zero_f32_d
    ctx.cstar_nums = []
    ctx.cstar_dens = []
    ctx.actor_stepped = False
    ctx.actor_lr_mult_used = float(self._actor_lr_rollback_mult)
    ctx.actor_nonfinite_rolled_back = False
    ctx.kl_rb_pending = None
    ctx.kl_rollback_triggered = False
    ctx.kl_rollback_val = 0.0
    ctx.kl_rollback_repeat_halt = False
    ctx.pion_act_now = bool(ctx.sched["pion_active"])
    ctx.hb_act_now = bool(ctx.sched["hb_active"])
    ctx.actor_mb_fn = self._get_actor_mb_step_fn(ctx.pion_act_now, ctx.hb_act_now)
    ctx.actor_acc_opt_fn = self._get_actor_apply_accum_opt_fn(ctx.pion_act_now, ctx.hb_act_now)
    ctx.critic_mb_fn = self._get_critic_mb_step_fn(ctx.pion_act_now, ctx.hb_act_now)
    ctx.actor_opd_buf_fn = self._get_actor_opd_buf_step_fn(ctx.pion_act_now, ctx.hb_act_now)
    ctx.pion_ramp_d = (
        _put_one(np.float32(ctx.sched["pion_ramp"]), self._sharding)
        if self._use_pion_warmup
        else None
    )
    ctx.v73_lr_mult_d = (
        _put_one(np.float32(ctx.sched["v73_new_layer_lr_mult"]), self._sharding)
        if self._use_v73_lr_mult
        else None
    )

    def _make_opt_tail(
        reset_m_d: jax.Array | None,
        l2_init_p: ParamsDict | None = None,
    ) -> tuple[Any, ...]:
        if l2_init_p is not None:
            return (
                ctx.pion_ramp_d if self._use_pion_warmup else None,
                reset_m_d if self._use_pion_warmup else None,
                ctx.v73_lr_mult_d if self._use_v73_lr_mult else None,
                l2_init_p,
            )
        if self._use_v73_lr_mult:
            return (
                ctx.pion_ramp_d if self._use_pion_warmup else None,
                reset_m_d if self._use_pion_warmup else None,
                ctx.v73_lr_mult_d,
            )
        if self._use_pion_warmup:
            return (ctx.pion_ramp_d, reset_m_d)
        return ()

    ctx._make_opt_tail = _make_opt_tail
    ctx.actor_l2_init_in = self.actor_init_params if self._actor_l2_init_wd > 0.0 else None
    ctx.critic_l2_init_in = self.privq_init_params if self._critic_l2_init_wd > 0.0 else None
    if self._use_actor_gpa:
        if ctx.sched["critic_only"]:
            self._actor_gpa_synced_after_warmup = False
        elif (not self._actor_gpa_synced_after_warmup) and (int(ctx.rl_cfg.critic_warmup_gens) > 0):
            ctx.actor_opt = ctx.actor_opt._replace(
                gpa_z=jax.tree.map(
                    lambda w: jax.device_put(
                        jnp.array(w, dtype=jnp.float32, copy=True), self._sharding
                    ),
                    ctx.actor_p,
                )
            )
            self._actor_gpa_synced_after_warmup = True
