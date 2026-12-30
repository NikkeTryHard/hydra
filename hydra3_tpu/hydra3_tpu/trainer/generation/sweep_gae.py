from __future__ import annotations

import numpy as np

from ... import model as _model_mod
from ..exposure_helpers import _accumulate_hero_kyoku_outcomes
from ..league_metrics_helpers import _put_tuple
from .state import GenerationState


def run_sweep_and_gae(self, ctx: GenerationState) -> None:
    if ctx.can_pipeline_sweeps:
        ctx.flat_v_raw = tuple(
            ctx.pipe_v_res_c[c][g] for c in range(ctx.C) for g in range(ctx.n_pipe_c)
        )
        if self._use_actor_vh_priv:
            ctx.pipe_v_state_groups = tuple(x[0] for x in ctx.flat_v_raw)
            ctx.pipe_pv_rk4_groups = tuple(x[1] for x in ctx.flat_v_raw)
            ctx.pipe_pv_hlg_groups = tuple(x[2] for x in ctx.flat_v_raw)
        else:
            ctx.pipe_v_state_groups = ctx.flat_v_raw
            ctx.pipe_pv_rk4_groups = None
            ctx.pipe_pv_hlg_groups = None
        ctx.pipe_v_res_c.clear()
        if ctx.defer_pipe_actor_ema:
            ctx.pipe_ema_res_c.clear()
            if (
                (ctx.compact_g_d is not None)
                and (ctx.compact_inv_d is not None)
                and (ctx.ema_target_groups > 0)
            ):
                ctx.sweep_post_pipe_fn = self._get_sweep_post_gae_pipelined_fn(
                    True, ctx.skip_crit_slab, post_actor_ema_groups=ctx.ema_target_groups
                )
                ctx.sweep_out = ctx.sweep_post_pipe_fn(
                    ctx.actor_ema_ro,
                    ctx.privq_ema_ro,
                    ctx.pkts_all,
                    ctx.ch_local_all,
                    ctx.hero_all,
                    ctx.outcomes_tb,
                    ctx.boot_tuple,
                    ctx.pipe_v_state_groups,
                    ctx.compact_g_d,
                    ctx.compact_inv_d,
                    ctx.pipe_pv_rk4_groups,
                    ctx.pipe_pv_hlg_groups,
                    **ctx.si_sweep_kw,
                )
            else:
                ctx.sweep_post_pipe_fn = self._get_sweep_post_gae_pipelined_fn(
                    True, ctx.skip_crit_slab, post_actor_ema_groups=-1
                )
                ctx.sweep_out = ctx.sweep_post_pipe_fn(
                    ctx.actor_ema_ro,
                    ctx.privq_ema_ro,
                    ctx.pkts_all,
                    ctx.ch_local_all,
                    ctx.hero_all,
                    ctx.outcomes_tb,
                    ctx.boot_tuple,
                    ctx.pipe_v_state_groups,
                    ctx.pipe_pv_rk4_groups,
                    ctx.pipe_pv_hlg_groups,
                    **ctx.si_sweep_kw,
                )
        else:
            ctx.pipe_ema_groups = (
                tuple(ctx.pipe_ema_res_c[c][g] for c in range(ctx.C) for g in range(ctx.n_pipe_c))
                if ctx.pipe_actor_ema_on
                else None
            )
            ctx.pipe_ema_res_c.clear()
            ctx.sweep_post_pipe_fn = self._get_sweep_post_gae_pipelined_fn(
                ctx.need_actor_ema, ctx.skip_crit_slab
            )
            ctx.sweep_out = ctx.sweep_post_pipe_fn(
                ctx.privq_ema_ro,
                ctx.pkts_all,
                ctx.ch_local_all,
                ctx.hero_all,
                ctx.outcomes_tb,
                ctx.boot_tuple,
                ctx.pipe_v_state_groups,
                ctx.pipe_ema_groups,
                ctx.pipe_pv_rk4_groups,
                ctx.pipe_pv_hlg_groups,
                **ctx.si_sweep_kw,
            )
            ctx.pipe_ema_groups = None
        ctx.flat_v_raw = None
        ctx.pipe_v_state_groups = None
        ctx.pipe_pv_rk4_groups = None
        ctx.pipe_pv_hlg_groups = None
    elif (
        ctx.need_actor_ema
        and (ctx.compact_g_d is not None)
        and (ctx.compact_inv_d is not None)
        and (ctx.ema_target_fn is not None)
    ):
        ctx.eff_ema_fn = (
            self._get_sweep_noslab_fn(True, ctx.ema_target_groups)
            if ctx.skip_crit_slab
            else ctx.ema_target_fn
        )
        ctx.sweep_out = ctx.eff_ema_fn(
            ctx.actor_ema_ro,
            ctx.privq_ema_ro,
            ctx.pkts_all,
            ctx.ch_local_all,
            ctx.old_all,
            ctx.hero_all,
            ctx.outcomes_tb,
            ctx.boot_tuple,
            ctx.compact_g_d,
            ctx.compact_inv_d,
            **ctx.si_sweep_kw,
        )
    else:
        ctx.need_actor_ema_d = self._true_d if ctx.need_actor_ema else self._false_d
        ctx.sweep_fn = (
            self._get_sweep_noslab_fn(ctx.need_actor_ema, 0)
            if ctx.skip_crit_slab
            else (self._sweep_and_gae_full if ctx.need_actor_ema else self._sweep_and_gae_no_ema)
        )
        ctx.sweep_out = ctx.sweep_fn(
            ctx.actor_ema_ro,
            ctx.privq_ema_ro,
            ctx.pkts_all,
            ctx.ch_local_all,
            ctx.old_all,
            ctx.hero_all,
            ctx.outcomes_tb,
            ctx.boot_tuple,
            ctx.need_actor_ema_d,
            **ctx.si_sweep_kw,
        )
    ctx.si_raw_all = None
    if ctx.cnt_kyoku > 0:
        ctx.kd_flat = np.flatnonzero(ctx.outs_kd.reshape(-1))
        if ctx.kd_flat.size > 0:
            ctx.ron_kd_all = (
                (np.asarray(ctx.kd_ron_host.reshape(-1)[ctx.kd_flat], dtype=np.uint8) > 0)
                if ctx.kd_ron_host is not None
                else np.zeros((ctx.kd_flat.size,), dtype=np.bool_)
            )
            (
                ctx.cnt_hero_kyoku,
                ctx.cnt_hero_fuuro_kyoku,
                ctx.cnt_hero_dama_wins,
                ctx.cnt_hero_dealin,
            ) = _accumulate_hero_kyoku_outcomes(
                ctx.outs_ds4.reshape(-1, 4)[ctx.kd_flat],
                ctx.ron_kd_all,
                ctx.kd_hm_host.reshape(-1, 4)[ctx.kd_flat] if ctx.kd_hm_host is not None else None,
                kyoku_open_mask_kd=(
                    ctx.kd_open_host.reshape(-1)[ctx.kd_flat]
                    if ctx.kd_open_host is not None
                    else None
                ),
                kyoku_dama_win_mask_kd=(
                    ctx.kd_dama_host.reshape((-1,) + ctx.kd_dama_tail)[ctx.kd_flat]
                    if ctx.kd_dama_host is not None
                    else None
                ),
            )
    (
        ctx.ema_all,
        ctx.q_all,
        ctx.adv_all,
        ctx.rk4_all,
        ctx.hlg_all,
        ctx.hlgm_all,
        ctx.crit_slab,
        ctx.adv_mean_d,
        ctx.adv_std_d,
    ) = ctx.sweep_out[:9]
    ctx.sw_pos = 9
    ctx.adv_spread_thr_d = None
    if ctx.rl_cfg.adv_spread_filter_q > 0.0:
        ctx.adv_spread_thr_d = ctx.sweep_out[ctx.sw_pos]
        ctx.sw_pos += 1
    ctx.v_state_all = None
    if (
        ctx.rl_cfg.adaptive_dr_cstar
        or self._use_vr3_otb
        or (not ctx.rl_cfg.use_q_boost)
        or self._use_single_interv
    ):
        ctx.v_state_all = ctx.sweep_out[ctx.sw_pos]
        ctx.sw_pos += 1
    ctx.crn_beta_d = None
    ctx.crn_match_d = None
    ctx.crn_num_d = None
    ctx.crn_den_d = None
    if ctx.use_crn_key and (not self._use_vr2):
        ctx.crn_beta_d = ctx.sweep_out[ctx.sw_pos]
        ctx.crn_match_d = ctx.sweep_out[ctx.sw_pos + 1]
        ctx.crn_num_d = ctx.sweep_out[ctx.sw_pos + 2]
        ctx.crn_den_d = ctx.sweep_out[ctx.sw_pos + 3]
        ctx.sw_pos += 4
    ctx.opp_cv_cov_d = None
    ctx.opp_cv_var_d = None
    if self._use_qboost_4seat:
        ctx.opp_cv_cov_d = ctx.sweep_out[ctx.sw_pos]
        ctx.opp_cv_var_d = ctx.sweep_out[ctx.sw_pos + 1]
        ctx.sw_pos += 2
    ctx.priv_q_rk4_probs_all = None
    if self._use_actor_qpub:
        ctx.priv_q_rk4_probs_all = ctx.sweep_out[ctx.sw_pos]
        ctx.sw_pos += 1
    ctx.priv_v_rk4_probs_all = None
    ctx.priv_v_hlg_probs_all = None
    if self._use_actor_vh_priv:
        ctx.priv_v_rk4_probs_all = ctx.sweep_out[ctx.sw_pos]
        ctx.priv_v_hlg_probs_all = ctx.sweep_out[ctx.sw_pos + 1]
        ctx.sw_pos += 2
    ctx.opp_cv4_cat_tb_d = None
    if self._use_vr3_opp_cv4:
        ctx.opp_cv4_cat_tb_d = ctx.sweep_out[ctx.sw_pos]
        ctx.sw_pos += 1
    ctx.draw_cv37_tb_d = None
    ctx.draw_cv37_onpol_bundle = None
    if (
        self._use_draw_cv37
        and callable(getattr(_model_mod, "draw_cv37_forward", None))
        and callable(getattr(_model_mod, "extract_chosen_sc_mid_act", None))
    ):
        ctx.draw_cv37_tb_d = ctx.sweep_out[ctx.sw_pos]
        ctx.draw_cv37_onpol_bundle = ctx.sweep_out[ctx.sw_pos + 1]
        ctx.sw_pos += 2
    ctx.si_batch_all = None
    ctx.si_stats_d = None
    if self._use_single_interv:
        ctx.si_batch_all = ctx.sweep_out[ctx.sw_pos]
        ctx.si_stats_d = ctx.sweep_out[ctx.sw_pos + 1]
        ctx.sw_pos += 2
    ctx.vr2_pre_dev = None
    if self._use_vr2:
        assert ctx.aivat_delta20_host is not None and self._vr2_estimator is not None
        ctx.w_lag_host_vr2 = (
            self._vr2_w_lag_k.copy()
            if (self._use_vr2_by_profile and self._vr2_w_lag_k is not None)
            else self._vr2_estimator.w_lag.copy()
        )
        ctx.vr2_pre_dev = _put_tuple(
            (
                ctx.aivat_delta20_host,
                ctx.w_lag_host_vr2,
                np.float32(ctx.sched["alpha_q"]),
                self._cstar_cat_np.copy(),
            ),
            self._sharding,
        )
        ctx.aivat_delta20_host = None
    ctx.ema_rollout_cache_kind = (
        ""
        if (ctx.rl_cfg.kl_ref_frozen_bc or ctx.kl_ref_params is not ctx.state.actor_ema)
        else "actor_ema"
    )
    ctx.pre_fork_root = None
    ctx.actor_ema_inf_f = None
    ctx.privq_ema_inf_f = None
    ctx.privq_ema_boot_f = None
    if ctx.do_forks and ctx.actual_pairs > 0 and (not ctx.use_asi_ppi):
        ctx.actor_ema_inf_f = self._with_actor_infer(
            ctx.state.actor_ema, cache_kind=ctx.ema_rollout_cache_kind
        )
        ctx.privq_ema_inf_f = self._with_privq_infer(ctx.state.privq_ema)
        ctx.privq_ema_boot_f = self._with_privq_boot_infer(ctx.state.privq_ema)
        ctx.pre_fork_root = self._prepare_crn_fork_root(
            ctx.actor_ema_inf_f,
            ctx.privq_ema_inf_f,
            ctx.pool,
            ctx.gen,
            ctx.actual_pairs,
            fork_prof_seat_np=ctx.fork_prof_seat_np,
        )
    ctx.aivat_n_imag_kyoku = 0
    ctx.aivat_ch20_std = 0.0
    ctx.ch20_std_d = None
    ctx.ch20_d = None
    ctx.aivat_ms = 0.0
    ctx.t_imag_host_s = 0.0
