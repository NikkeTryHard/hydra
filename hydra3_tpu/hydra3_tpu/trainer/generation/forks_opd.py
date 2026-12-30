from __future__ import annotations

import time

import jax
import numpy as np

from ..league_metrics_helpers import _put_one
from ..misc_helpers import madow_systematic_pps
from .state import GenerationState


def run_forks_and_opd(self, ctx: GenerationState) -> None:
    ctx.t_fk0 = time.perf_counter()
    self._last_fork_prism_forced_frac = 0.0
    ctx.fork_batch = None
    if ctx.do_forks and ctx.actual_pairs > 0:
        ctx.sel_snap_idx_np = None
        ctx.ipw_weights_np = None
        ctx.run_fork_now = True
        if ctx.use_asi_ppi:
            if ctx.asi_count > 0:
                ctx.cand_idx_pad = np.zeros((self._asi_cand_cap,), dtype=np.int32)
                ctx.cand_idx_pad[: ctx.asi_count] = ctx.asi_flat_idx[: ctx.asi_count]
                ctx.old_c_d, ctx.q_c_d = self._gather_asi_cand(
                    ctx.old_all, ctx.q_all, _put_one(ctx.cand_idx_pad, self._sharding)
                )
                ctx.old_c_h, ctx.q_c_h = jax.device_get((ctx.old_c_d, ctx.q_c_d))
                ctx.old_c = np.asarray(ctx.old_c_h, dtype=np.float32)[: ctx.asi_count]
                ctx.q_c = np.asarray(ctx.q_c_h, dtype=np.float32)[: ctx.asi_count]
                ctx.lc_c = ctx.asi_lc[: ctx.asi_count]
                ctx.rii_c = ctx.asi_riichi[: ctx.asi_count].astype(np.float64)
                ctx.call_c = ctx.asi_call[: ctx.asi_count].astype(np.float64)

                ctx.slot_k_c = np.arange(32, dtype=np.int32)[None, :]
                ctx.vbk_c = ctx.slot_k_c < ctx.lc_c[:, None]
                ctx.p_raw_c = np.where(ctx.vbk_c, np.exp(np.clip(ctx.old_c, -30.0, 0.0)), 0.0)
                ctx.z_c = np.sum(ctx.p_raw_c, axis=1, keepdims=True)
                ctx.p_c = np.where(
                    ctx.z_c > 1.0e-7, ctx.p_raw_c / np.maximum(ctx.z_c, 1.0e-30), 0.0
                )
                ctx.v_c_exp = np.sum(ctx.p_c * np.where(ctx.vbk_c, ctx.q_c, 0.0), axis=1)
                ctx.dq_c = np.where(ctx.vbk_c, ctx.q_c - ctx.v_c_exp[:, None], 0.0)
                ctx.sigma_q_c = np.sqrt(
                    np.maximum(np.sum(ctx.p_c * ctx.dq_c * ctx.dq_c, axis=1), 0.0)
                ).astype(np.float64)

                ctx.q_max_c = np.max(np.where(ctx.vbk_c, ctx.q_c, -1.0e30), axis=1).astype(
                    np.float64
                )
                ctx.argmax_pi_c = np.argmax(np.where(ctx.vbk_c, ctx.old_c, -1.0e30), axis=1)
                ctx.q_argmax_pi_c = ctx.q_c[np.arange(ctx.asi_count), ctx.argmax_pi_c].astype(
                    np.float64
                )
                ctx.regret_gap_c = np.maximum(ctx.q_max_c - ctx.q_argmax_pi_c, 0.0)
                ctx.mean_sq_c = float(np.mean(ctx.sigma_q_c))
                ctx.u_scores = (
                    ctx.sigma_q_c
                    + 1.0 * ctx.regret_gap_c
                    + 0.5 * (ctx.rii_c + 0.5 * ctx.call_c) * ctx.mean_sq_c
                )

                if ctx.rl_cfg.fork_stop_at_kyoku and hasattr(ctx.pool, "get_fork_snap_live_walls"):
                    ctx.lw_c = np.asarray(
                        ctx.pool.get_fork_snap_live_walls(ctx.asi_count), dtype=np.float64
                    )
                    ctx.c_costs = np.maximum(4.0, 0.55 * ctx.lw_c + 4.0)
                else:
                    ctx.c_costs = np.ones((ctx.asi_count,), dtype=np.float64)

                if ctx.asi_count >= ctx.actual_pairs:
                    ctx.sel_snap_idx_np, ctx.ipw_weights_np = madow_systematic_pps(
                        ctx.u_scores,
                        ctx.c_costs,
                        ctx.actual_pairs,
                        ctx.rl_cfg.fork_asi_unif_frac,
                        ctx.fork_rng,
                    )
                else:
                    ctx.sel_sub, ctx.ipw_sub = madow_systematic_pps(
                        ctx.u_scores,
                        ctx.c_costs,
                        ctx.asi_count,
                        ctx.rl_cfg.fork_asi_unif_frac,
                        ctx.fork_rng,
                    )
                    ctx.sel_snap_idx_np = np.zeros((ctx.actual_pairs,), dtype=np.int32)
                    ctx.sel_snap_idx_np[: ctx.asi_count] = ctx.sel_sub
                    ctx.ipw_weights_np = np.zeros((ctx.actual_pairs,), dtype=np.float32)
                    ctx.ipw_weights_np[: ctx.asi_count] = ctx.ipw_sub

                ctx.w_sum = float(np.sum(ctx.ipw_weights_np))
                ctx.w_sq = float(np.sum(ctx.ipw_weights_np.astype(np.float64) ** 2))
                ctx.fork_asi_ess = (
                    (ctx.w_sum * ctx.w_sum / max(ctx.w_sq, 1.0e-12)) if ctx.w_sq > 0.0 else 0.0
                )
                ctx.fork_ref_action_ids = ctx.asi_exec_act[ctx.sel_snap_idx_np].copy()
                ctx.fork_unif_mask = ctx.ipw_weights_np >= 0.999
                if not bool(np.any(ctx.fork_unif_mask)):
                    ctx.fork_unif_mask = np.ones((ctx.actual_pairs,), dtype=np.bool_)
            else:
                ctx.run_fork_now = False

        if ctx.run_fork_now:
            if ctx.actor_ema_inf_f is None:
                ctx.actor_ema_inf_f = self._with_actor_infer(
                    ctx.state.actor_ema, cache_kind=ctx.ema_rollout_cache_kind
                )
            if ctx.privq_ema_inf_f is None:
                ctx.privq_ema_inf_f = self._with_privq_infer(ctx.state.privq_ema)
            if ctx.privq_ema_boot_f is None:
                ctx.privq_ema_boot_f = self._with_privq_boot_infer(ctx.state.privq_ema)
            ctx.fork_prof_sel = None
            if ctx.fork_prof_seat_np is not None:
                ctx.fork_prof_sel = (
                    ctx.fork_prof_seat_np[ctx.sel_snap_idx_np[: ctx.actual_pairs]]
                    if ctx.sel_snap_idx_np is not None
                    else ctx.fork_prof_seat_np[: ctx.actual_pairs]
                )
            ctx.fork_batch = self._run_crn_forks(
                ctx.actor_ema_inf_f,
                ctx.privq_ema_inf_f,
                ctx.pool,
                ctx.gen,
                ctx.actual_pairs,
                ctx.fork_unif_mask,
                ctx.fork_ref_action_ids,
                privq_ema_boot=ctx.privq_ema_boot_f,
                snap_indices_np=ctx.sel_snap_idx_np,
                pair_weights_np=ctx.ipw_weights_np,
                pre_root=ctx.pre_fork_root,
                fork_prof_seat_np=ctx.fork_prof_sel,
            )
    ctx.pre_fork_root = None
    ctx.actor_ema_inf_f = None
    ctx.privq_ema_inf_f = None
    ctx.privq_ema_boot_f = None
    ctx.t_fork_s = time.perf_counter() - ctx.t_fk0
    ctx.t_opd0 = time.perf_counter()
    ctx.opd_targets_all = None
    if self._has_opd and (not ctx.sched["critic_only"]):
        if self._opd_mode == "1ply":
            assert self._compute_opd_1ply_targets is not None
            ctx.opd_targets_all = self._compute_opd_1ply_targets(
                ctx.pkts_all, ctx.old_all, ctx.ema_all, ctx.q_all, ctx.hero_all
            )
        elif self._opd_mode == "hybrid_4ply":
            ctx.opd_targets_all = self._build_opd_hybrid_targets(
                ctx.opd_captured_roots,
                ctx.old_all,
                ctx.ema_all,
                self._with_privq_infer(ctx.state.privq_ema),
                self._with_actor_infer(ctx.state.actor_ema, cache_kind=ctx.ema_rollout_cache_kind),
                self._with_privq_boot_infer(ctx.state.privq_ema),
                ctx.gen,
                ctx.n_grp_total,
                ctx.B_micro,
                actor_belief_params=self._with_actor_ro(
                    ctx.state.actor_ema, cache_kind=ctx.ema_rollout_cache_kind
                ),
                use_eq_anchor=ctx.need_actor_ema,
            )
    ctx.opd_captured_roots.clear()
    ctx.t_opd_s = time.perf_counter() - ctx.t_opd0
    ctx.t_ks0 = time.perf_counter()
    ctx.ks_teacher_logp_all = None
    ctx.ks_beta_d = None
    if ctx.do_kickstart:
        assert self._ks_teacher_full_fn is not None
        if (
            (ctx.compact_g_d is not None)
            and (ctx.compact_inv_d is not None)
            and (ctx.ks_target_fn is not None)
        ):
            ctx.ks_teacher_logp_all = ctx.ks_target_fn(
                ctx.pkts_all, ctx.compact_g_d, ctx.compact_inv_d
            )
        else:
            ctx.ks_teacher_logp_all = self._ks_teacher_full_fn(ctx.pkts_all)
        self._ks_teacher_calls += 1
        ctx.ks_beta_d = _put_one(np.float32(ctx.sched["kickstart_beta"]), self._sharding)
    ctx.t_ks_s = (time.perf_counter() - ctx.t_ks0) if ctx.do_kickstart else 0.0
