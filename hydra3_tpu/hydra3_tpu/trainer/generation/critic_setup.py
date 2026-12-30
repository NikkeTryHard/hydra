from __future__ import annotations

import time

import jax
import numpy as np

from .state import GenerationState


def prepare_critic_update(self, ctx: GenerationState) -> None:
    ctx.pkts_all = None
    ctx.ch_local_all = None
    ctx.old_all = None
    ctx.ema_all = None
    ctx.q_all = None
    ctx.hero_all = None
    ctx.adv_all = None
    ctx.rk4_all = None
    ctx.hlg_all = None
    ctx.hlgm_all = None
    ctx.outcomes_tb = None
    ctx.boot_tuple = None
    ctx.boot_pkts = None
    ctx.sweep_out = None
    ctx.cap_grp_payload = None
    ctx.h2d_bf16_d = None
    ctx.h2d_tail_d = None
    ctx.h2d_old_lp_d = None
    ctx.h2d_ch_local_d = None
    ctx.p_ch_d = None
    ctx.cur_pend = None
    ctx.cur_pend_opt = None
    ctx.out_dev = None
    ctx.compact_g_d = None
    ctx.compact_inv_d = None
    ctx.actor_ema_ro = None
    ctx.privq_ema_ro = None
    ctx.v_state_all = None
    ctx.opd_targets_all = None
    ctx.ks_teacher_logp_all = None
    ctx.ks_beta_d = None
    ctx.priv_q_rk4_probs_all = None
    ctx.priv_v_rk4_probs_all = None
    ctx.priv_v_hlg_probs_all = None
    ctx.opp_cv4_cat_tb_d = None
    ctx.draw_cv37_tb_d = None
    ctx.si_batch_all = None
    ctx.actor_inf = None
    ctx.actor_ro = None
    ctx.opp_ro_gen_cache.clear()
    for _omp_loop_44 in range(ctx.C):
        ctx.c_tv = _omp_loop_44
        ctx._join_tv_capture_cohort(ctx.c_tv)
    for _omp_loop_45 in ctx.tv_cap_futs:
        ctx.fut = _omp_loop_45
        ctx.fut.result()
    ctx.tv_cap_futs.clear()
    for _omp_loop_46 in ctx.tv_commit_futs:
        ctx.fut = _omp_loop_46
        ctx.tv_verified_this_gen += int(ctx.fut.result())
    ctx.tv_commit_futs.clear()
    ctx.tv_active = (
        self._has_tv_feature
        and (self._tv_ring is not None)
        and (self._tv_ring.v_fill >= self._tv_min_fill)
    )
    ctx.tv_passes = max(1, int(ctx.rl_cfg.tv_critic_passes))
    ctx.eff_critic_epochs = (
        ctx.rl_cfg.critic_epochs if ctx.rl_cfg.critic_epochs > 0 else ctx.rl_cfg.ppo_epochs
    )
    ctx.tv_ring_dev = (
        self._tv_ring.sync_verified_to_device(self.device)
        if (
            self._has_tv_feature
            and self._tv_ring is not None
            and (self._use_unified_tv or ctx.tv_active)
        )
        else None
    )
    ctx.tv_fill_i = max(1, self._tv_ring.v_fill) if self._tv_ring is not None else 1
    (
        ctx.c_lr,
        ctx.tv_fill_d,
        ctx.tv_w_d,
        ctx.tv_np_onpol_d,
        ctx.tv_np_rep_d,
        ctx.fork_w_d,
        ctx.eff_privq_ema_d,
    ) = jax.device_put(
        (
            np.float32(ctx.sched["critic_lr"]),
            np.int32(ctx.tv_fill_i),
            np.float32(ctx.rl_cfg.tv_critic_weight / float(ctx.tv_passes)),
            np.int32(ctx.tv_passes),
            np.int32(1),
            np.float32(ctx.eff_fork_pair_weight),
            np.float32(ctx.sched["eff_privq_ema"]),
        ),
        self._sharding,
    )
    ctx.false_d = self._false_d
    ctx.true_d = self._true_d
    ctx.zero_extra_grads = (
        self._get_zero_privq_grads(ctx.state.privq) if self._has_extra_grad_input else None
    )
    ctx.n_crit_grp_mb = self._crit_n_grp_mb
    ctx.onpol_slot_start_d = self._zero_i32_d
    if ctx.rl_cfg.critic_replay_gens > 0:
        ctx.onpol_slot = self._replay_ring.push_generation_slab(ctx.crit_slab, self.device)
        ctx.crit_slab = None
        assert self._replay_ring.slab is not None
        ctx.crit_source_slab = self._replay_ring.slab
        ctx.onpol_mb_indices = self._onpol_mb_indices_by_slot[ctx.onpol_slot]
        assert self._replay_ring._slot_starts_d is not None
        ctx.onpol_slot_start_d = self._replay_ring._slot_starts_d[ctx.onpol_slot]
    else:
        ctx.crit_source_slab = ctx.crit_slab
        ctx.onpol_mb_indices = self._onpol_mb_indices_by_slot[0]
    if getattr(self, "_sync_phase_timers", False):
        jax.block_until_ready(ctx.actor_p)
    ctx.t_actor_s = time.perf_counter() - ctx.t_act0
