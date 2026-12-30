from __future__ import annotations

import math

from ..packets import TrainState
from .state import GenerationState


def finalize_generation_telemetry(self, ctx: GenerationState):
    if self._has_opd_buffer:
        ctx.metrics["opd_buf_ms"] = ctx.t_opd_buf_s * 1000.0
        ctx.metrics["opd_buf_active_shards"] = float(ctx.opd_buf_tel.get("active_shards", 0))
        ctx.metrics["opd_buf_active_roots"] = float(ctx.opd_buf_tel.get("total_active_roots", 0))
        ctx.metrics["opd_buf_override_roots"] = float(ctx.opd_buf_tel.get("override_roots", 0))
        ctx.metrics["opd_buf_mean_passes"] = float(ctx.opd_buf_tel.get("mean_passes", 0.0))
        ctx.metrics["opd_buf_retired_shards"] = float(ctx.opd_buf_tel.get("retired_shards", 0))
        for _omp_loop_64 in ctx.hs["opd_buf_aux"].items():
            (ctx.k_ob, ctx.v_ob) = _omp_loop_64
            ctx.metrics[ctx.k_ob] = float(ctx.v_ob)
        for _omp_loop_65 in (
            "opd_buf_loss",
            "opd_buf_grad_ratio",
            "opd_buf_kl_drift",
            "opd_buf_ov_retention",
        ):
            ctx.k_ob_def = _omp_loop_65
            ctx.metrics.setdefault(ctx.k_ob_def, 0.0)
    if self._use_single_interv:
        ctx.metrics["si_ess_frac"] = float(ctx.hs.get("si_ess_frac", 0.0))
        ctx.metrics["si_w_traj_max"] = float(ctx.hs.get("si_w_traj_max", 0.0))
        ctx.metrics["si_trig_rate"] = float(ctx.hs.get("si_trig_rate", 0.0))
        ctx.metrics["si_elig_rate"] = float(ctx.hs.get("si_elig_rate", 0.0))
        ctx.metrics["si_rb_loss"] = float(ctx.metrics.get("actor/si_rb_loss", 0.0))
        ctx.metrics["si_rb_tr_clip_frac"] = float(ctx.metrics.get("actor/si_rb_tr_clip_frac", 0.0))
    if self._has_kickstart:
        ctx.metrics["kickstart_beta"] = float(ctx.sched["kickstart_beta"])
        ctx.metrics["kickstart_ms"] = ctx.t_ks_s * 1000.0
        ctx.metrics["ks_loss"] = float(ctx.metrics.get("actor/loss_ks", 0.0))
        ctx.metrics["ks_kl_fwd"] = float(ctx.metrics.get("actor/ks_kl_fwd", 0.0))
        ctx.metrics["ks_top1_agree"] = float(ctx.metrics.get("actor/ks_top1_agree", 0.0))
        ctx.metrics["ks_grad_ratio"] = float(ctx.metrics.get("actor/ks_grad_ratio", 0.0))
    if self._has_opd:
        ctx.metrics["opd_ms"] = ctx.t_opd_s * 1000.0
        if "actor/loss_opd" in ctx.metrics:
            ctx.metrics["opd_loss"] = ctx.metrics["actor/loss_opd"]
            ctx.metrics["opd_kl_rev"] = ctx.metrics.get("actor/opd_kl_rev", 0.0)
            ctx.metrics["opd_kl_fwd"] = ctx.metrics.get("actor/opd_kl_fwd", 0.0)
            ctx.metrics["opd_top1_overlap"] = ctx.metrics.get("actor/opd_top1_overlap", 0.0)
            ctx.metrics["opd_override_rate"] = ctx.metrics.get("actor/opd_override_rate", 0.0)
            ctx.metrics["opd_hard_frac"] = ctx.metrics.get("actor/opd_hard_frac", 0.0)
            ctx.metrics["opd_jensen_gap"] = ctx.metrics.get("actor/opd_jensen_gap", 0.0)
            ctx.metrics["opd_purif_gamma"] = ctx.metrics.get("actor/opd_purif_gamma", 1.0)
            ctx.metrics["opd_active_rows"] = ctx.metrics.get("actor/opd_active_rows", 0.0)
            ctx.metrics["opd_ts_fkl_rate"] = ctx.metrics.get("actor/opd_ts_fkl_rate", 0.0)
            ctx.metrics["opd_grad_ratio"] = ctx.metrics.get("actor/opd_grad_ratio", 0.0)
            if "actor/opd_cal_n" in ctx.metrics:
                ctx.cal_n_h = float(ctx.metrics["actor/opd_cal_n"])
                ctx.cal_sx_h = float(ctx.metrics.get("actor/opd_cal_sx", 0.0))
                ctx.cal_sy_h = float(ctx.metrics.get("actor/opd_cal_sy", 0.0))
                ctx.cal_sxx_h = float(ctx.metrics.get("actor/opd_cal_sxx", 0.0))
                ctx.cal_sxy_h = float(ctx.metrics.get("actor/opd_cal_sxy", 0.0))
                if ctx.cal_n_h >= 2.0:
                    ctx.cal_vx_h = ctx.cal_sxx_h - (ctx.cal_sx_h * ctx.cal_sx_h) / max(
                        ctx.cal_n_h, 1.0
                    )
                    ctx.cal_cxy_h = ctx.cal_sxy_h - (ctx.cal_sx_h * ctx.cal_sy_h) / max(
                        ctx.cal_n_h, 1.0
                    )
                    if ctx.cal_vx_h > 1.0e-10:
                        ctx.cal_slope_h = ctx.cal_cxy_h / max(ctx.cal_vx_h, 1.0e-12)
                    elif ctx.cal_sxx_h > 1.0e-10:
                        ctx.cal_slope_h = ctx.cal_sxy_h / max(ctx.cal_sxx_h, 1.0e-12)
                    else:
                        ctx.cal_slope_h = 0.0
                else:
                    ctx.cal_slope_h = 0.0
                ctx.metrics["opd_override_calibration_slope"] = float(ctx.cal_slope_h)
                ctx.metrics["actor/opd_override_calibration_slope"] = float(ctx.cal_slope_h)
            else:
                ctx.metrics["opd_override_calibration_slope"] = ctx.metrics.get(
                    "actor/opd_override_calibration_slope", 0.0
                )
    if "critic/q_act_rk4_ce" in ctx.metrics:
        ctx.metrics["q_act_rk4_ce"] = ctx.metrics["critic/q_act_rk4_ce"]
        if "critic/q_opp_rk4_ce" in ctx.metrics:
            ctx.metrics["q_opp_rk4_ce"] = ctx.metrics["critic/q_opp_rk4_ce"]
        ctx.metrics["q_mse"] = ctx.metrics["critic/q_mse"]
        ctx.metrics["critic_ev"] = ctx.metrics.get("critic/critic_ev", 0.0)
        if math.isfinite(ctx.metrics["critic_ev"]):
            self._last_critic_ev = float(ctx.metrics["critic_ev"])
        ctx.metrics["critic_bias"] = ctx.metrics.get("critic/critic_bias", 0.0)
        ctx.metrics["rank4_ce"] = ctx.metrics["critic/v_rk4_ce"]
        ctx.metrics["hlgauss"] = ctx.metrics["critic/v_hlg_ce"]
        ctx.metrics["hlgauss_ce"] = ctx.metrics["critic/v_hlg_ce"]
    if "critic/loss_privq_tql_ent" in ctx.metrics:
        ctx.metrics["loss_privq_tql_ent"] = ctx.metrics["critic/loss_privq_tql_ent"]
        for _omp_loop_66 in range(self.privq_cfg.eff_depth):
            ctx.l_idx = _omp_loop_66
            ctx.k_ent = f"privq_attn_ent_l{ctx.l_idx}"
            if f"critic/{ctx.k_ent}" in ctx.metrics:
                ctx.metrics[ctx.k_ent] = ctx.metrics[f"critic/{ctx.k_ent}"]
        if "critic/privq_attn_ent_min" in ctx.metrics:
            ctx.metrics["privq_attn_ent_min"] = ctx.metrics["critic/privq_attn_ent_min"]
    if "tv/tv_q_mse" in ctx.metrics:
        ctx.metrics["tv_q_mse"] = ctx.metrics["tv/tv_q_mse"]
        ctx.metrics["tv_q_rk4_ce"] = ctx.metrics["tv/tv_q_rk4_ce"]
        ctx.metrics["tv_rk4_ce"] = ctx.metrics["tv/tv_v_rk4_ce"]
    if "tv_unif/tv_q_mse" in ctx.metrics:
        ctx.metrics["tv_unif_q_mse"] = ctx.metrics["tv_unif/tv_q_mse"]
        ctx.metrics["tv_unif_q_rk4_ce"] = ctx.metrics["tv_unif/tv_q_rk4_ce"]
        ctx.metrics["tv_unif_rk4_ce"] = ctx.metrics["tv_unif/tv_v_rk4_ce"]
        ctx.metrics["tv_unif_n"] = (
            float(min(512, self._tv_ring.u_fill)) if self._tv_ring is not None else 0.0
        )
    return (
        TrainState(
            actor=ctx.actor_p,
            actor_ema=ctx.actor_ema,
            actor_opt=ctx.actor_opt,
            privq=ctx.privq_p,
            privq_ema=ctx.privq_ema,
            privq_opt=ctx.privq_opt,
            rng_key=ctx.rng_key,
        ),
        ctx.metrics,
    )
