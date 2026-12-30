from __future__ import annotations

import math
import time

import numpy as np

from ...config import CAND_FEAT_COLS_V73, VR2_AIVAT_CHANNELS
from ...tpu_buffers import solve_vr2_ridge_by_profile
from ..infer_params import pack_boot_val_infer_params
from ..raw_unpack_split import _prefetch_d2h
from ..raw_views import _build_rollout_infer_from_packed
from .state import GenerationState


def finalize_ema_and_vr2(self, ctx: GenerationState) -> None:
    if ctx.actor_stepped:
        if ctx.actor_ro_w is not None:
            self._actor_ro_cache = (ctx.actor_p, ctx.actor_ro_w)
        if (ctx.actor_s35 is not None) or self.actor_cfg.uses_per_tile_readout:
            self._actor_infer_cache = (
                ctx.actor_p,
                _build_rollout_infer_from_packed(
                    ctx.actor_p, self.actor_cfg, ctx.actor_ro_w, ctx.actor_s35
                ),
            )
        if ctx.sync_kl_ref:
            if ctx.ref_reset_sync:
                ctx.actor_opt = self._apply_periodic_kl_ref_reset(
                    actor_p=ctx.actor_p,
                    actor_opt=ctx.actor_opt,
                    gen=ctx.gen,
                )
                assert self._actor_kl_ref is not None
                ctx.kl_ref_next = self._actor_kl_ref
                ctx.kl_ref_ro_w = ctx.actor_ro_w
                ctx.kl_ref_s35 = ctx.actor_s35
            else:
                ctx.kl_ref_next = ctx.actor_ema
                ctx.kl_ref_ro_w = ctx.actor_ema_ro_w
                ctx.kl_ref_s35 = ctx.actor_ema_s35
            if ctx.kl_ref_ro_w is not None:
                self._actor_ema_ro_cache = (ctx.kl_ref_next, ctx.kl_ref_ro_w)
            if (ctx.kl_ref_s35 is not None) or self.actor_cfg.uses_per_tile_readout:
                self._actor_ema_infer_cache = (
                    ctx.kl_ref_next,
                    _build_rollout_infer_from_packed(
                        ctx.kl_ref_next, self.actor_cfg, ctx.kl_ref_ro_w, ctx.kl_ref_s35
                    ),
                )
    if ctx.privq_ro_w is not None:
        self._privq_ro_cache = (ctx.privq_ema, ctx.privq_ro_w)
    if ctx.privq_s35 is not None:
        self._privq_infer_cache = (
            ctx.privq_ema,
            _build_rollout_infer_from_packed(
                ctx.privq_ema, self.privq_cfg, ctx.privq_ro_w, ctx.privq_s35
            ),
        )
    self._privq_boot_infer_cache = (
        ctx.privq_ema,
        pack_boot_val_infer_params(ctx.privq_ema, self.privq_cfg, ctx.privq_ro_w),
    )
    ctx.actor_ro_w = None
    ctx.actor_s35 = None
    ctx.actor_ema_ro_w = None
    ctx.actor_ema_s35 = None
    ctx.privq_ro_w = None
    ctx.privq_s35 = None
    ctx.kl_ref_ro_w = None
    ctx.kl_ref_s35 = None
    ctx.kl_ref_next = None
    ctx.run_tv_unif = self._tv_ring is not None and self._tv_ring.u_fill >= 256
    if ctx.run_tv_unif:
        assert self._tv_ring is not None
        ctx.ub = self._tv_ring.sample_uniform_eval_batch_split(512, self.device)
        if self._packed_tok_pub:
            ctx.ub_tok_arg = (ctx.ub[0], ctx.ub[1])
            ctx.ub_rest = ctx.ub[2:]
        else:
            ctx.ub_tok_arg = ctx.ub[0]
            ctx.ub_rest = ctx.ub[1:]
        ctx.ub_has_ext = bool(
            self._has_tok_ext and len(ctx.ub_rest) >= 7 and ctx.ub_rest[6].ndim == 3
        )
        ctx.ub_has_cf = bool(
            self._has_cand_feat
            and len(ctx.ub_rest) >= 8
            and ctx.ub_rest[7].ndim == 2
            and int(ctx.ub_rest[7].shape[-1]) == CAND_FEAT_COLS_V73
        )
        ctx.ub_u4_idx = 6 + int(ctx.ub_has_ext) + int(ctx.ub_has_cf)
        ctx.ub_u4 = ctx.ub_rest[ctx.ub_u4_idx] if len(ctx.ub_rest) > ctx.ub_u4_idx else None
        if ctx.ub_u4 is not None:
            ctx.ub_tail = (
                ctx.ub_rest[6] if ctx.ub_has_ext else None,
                ctx.ub_rest[7] if ctx.ub_has_cf else None,
                ctx.ub_u4,
            )
        elif ctx.ub_has_cf:
            ctx.ub_tail = (ctx.ub_rest[6], ctx.ub_rest[7])
        elif ctx.ub_has_ext:
            ctx.ub_tail = (ctx.ub_rest[6],)
        else:
            ctx.ub_tail = ()
        ctx.final_scalars_d = self._tv_unif_eval_append(
            self._with_privq_ro(ctx.privq_ema),
            ctx.ub_tok_arg,
            *ctx.ub_rest[:6],
            ctx.packed_scalars_d,
            *ctx.ub_tail,
        )
        ctx.ub = None
        ctx.ub_tok_arg = None
        ctx.ub_rest = None
        ctx.ub_tail = None
        ctx.ub_u4 = None
    else:
        ctx.final_scalars_d = ctx.packed_scalars_d
    _prefetch_d2h(ctx.final_scalars_d)
    ctx.fork_batch = None
    ctx.extra_leaves = None
    ctx.actor_aux_steps = None
    ctx.opd_buf_aux = None
    ctx.crit_aux = None
    ctx.tv_aux = None
    ctx.fork_aux = None
    ctx.actor_gns = None
    ctx.actor_gnas = None
    ctx.actor_gnbs = None
    ctx.actor_nfs = None
    ctx.privq_gns = None
    ctx.privq_gnas = None
    ctx.privq_gnbs = None
    ctx.privq_nfs = None
    ctx.cstar_nums = None
    ctx.cstar_dens = None
    ctx.packed_scalars_d = None
    ctx.crit_source_slab = None
    ctx.crit_slab = None
    ctx.crit_slab_in = None
    ctx.tv_ring_dev = None
    ctx.zero_extra_grads = None
    ctx.fk_g = None
    ctx.fk_g_rp = None
    ctx.tv_g = None
    ctx.new_eval_ema = None
    ctx.adv_mean_d = None
    ctx.adv_std_d = None
    ctx.ep0_init_kl = None
    ctx.adv_spread_thr_d = None
    ctx.crn_beta_d = None
    ctx.crn_match_d = None
    ctx.crn_num_d = None
    ctx.crn_den_d = None
    ctx.opp_cv_cov_d = None
    ctx.opp_cv_var_d = None
    ctx.si_stats_d = None
    ctx.hs_vec = np.asarray(ctx.final_scalars_d, dtype=np.float32)
    ctx.final_scalars_d = None
    ctx.aivat_w_l2_f = 0.0
    ctx.aivat_vr_factor_f = 1.0
    ctx.aivat_active_ch_i = 0
    if self._use_vr2 and ctx.vr2_gram_pack_d is not None and self._vr2_estimator is not None:
        ctx.t_solve0 = time.perf_counter()
        ctx.gp = np.asarray(ctx.vr2_gram_pack_d, dtype=np.float64)
        ctx.vr2_gram_pack_d = None
        if ctx.ch20_std_d is not None:
            ctx.aivat_ch20_std = float(ctx.ch20_std_d)
            ctx.ch20_std_d = None
        ctx.d_vr2 = int(self._vr2_estimator.dim)
        ctx.imag_ch_idx = int(self._aivat_base_ch)
        if (
            self._use_vr2_by_profile
            and (self._vr2_G_k is not None)
            and (self._vr2_b_k is not None)
            and (self._vr2_n_k is not None)
            and (self._vr2_has_k is not None)
            and (self._vr2_w_lag_k is not None)
        ):
            ctx.k_p = self._mu_k
            ctx.n_xtx = ctx.k_p * ctx.d_vr2 * ctx.d_vr2
            ctx.n_xty = ctx.k_p * ctx.d_vr2
            ctx.g_xtx_k = ctx.gp[: ctx.n_xtx].reshape(ctx.k_p, ctx.d_vr2, ctx.d_vr2)
            ctx.g_xty_k = ctx.gp[ctx.n_xtx : ctx.n_xtx + ctx.n_xty].reshape(ctx.k_p, ctx.d_vr2)
            ctx.g_cnt_k = ctx.gp[ctx.n_xtx + ctx.n_xty : ctx.n_xtx + ctx.n_xty + ctx.k_p]
            ctx.aivat_vr_factor_f = float(ctx.gp[ctx.n_xtx + ctx.n_xty + ctx.k_p])
            ctx.beta_v = float(self._vr2_estimator.ema_beta)
            ctx.one_m_v = 1.0 - ctx.beta_v
            for _omp_loop_54 in range(ctx.k_p):
                ctx.ki = _omp_loop_54
                ctx.cnt_i = float(ctx.g_cnt_k[ctx.ki])
                if (
                    math.isfinite(ctx.cnt_i)
                    and ctx.cnt_i > 0.0
                    and bool(np.all(np.isfinite(ctx.g_xtx_k[ctx.ki])))
                    and bool(np.all(np.isfinite(ctx.g_xty_k[ctx.ki])))
                ):
                    if not self._vr2_has_k[ctx.ki]:
                        self._vr2_G_k[ctx.ki] = ctx.g_xtx_k[ctx.ki]
                        self._vr2_b_k[ctx.ki] = ctx.g_xty_k[ctx.ki]
                        self._vr2_n_k[ctx.ki] = ctx.cnt_i
                        self._vr2_has_k[ctx.ki] = True
                    else:
                        self._vr2_G_k[ctx.ki] = (
                            ctx.beta_v * self._vr2_G_k[ctx.ki] + ctx.one_m_v * ctx.g_xtx_k[ctx.ki]
                        )
                        self._vr2_b_k[ctx.ki] = (
                            ctx.beta_v * self._vr2_b_k[ctx.ki] + ctx.one_m_v * ctx.g_xty_k[ctx.ki]
                        )
                        self._vr2_n_k[ctx.ki] = (
                            ctx.beta_v * self._vr2_n_k[ctx.ki] + ctx.one_m_v * ctx.cnt_i
                        )
            ctx.w_k_new, ctx.l2_k_new, ctx.act_k_new = solve_vr2_ridge_by_profile(
                self._vr2_G_k,
                self._vr2_b_k,
                self._vr2_n_k,
                max_abs_w=self._vr2_estimator.max_abs_w,
                corr_ridge=self._vr2_estimator.corr_ridge,
            )
            if self._vr2_estimator.imag_deal_m > 0 and ctx.d_vr2 > ctx.imag_ch_idx:
                for _omp_loop_55 in range(ctx.k_p):
                    ctx.ki = _omp_loop_55
                    if float(self._vr2_G_k[ctx.ki, ctx.imag_ch_idx, ctx.imag_ch_idx]) <= 1.0e-12:
                        ctx.w_k_new[ctx.ki, ctx.imag_ch_idx] = np.float32(
                            self._vr2_estimator.init_w_ch20
                        )
                        ctx.l2_k_new[ctx.ki] = float(
                            np.linalg.norm(ctx.w_k_new[ctx.ki].astype(np.float64))
                        )
            self._vr2_w_lag_k = ctx.w_k_new
            ctx.aivat_w_l2_f = float(np.mean(ctx.l2_k_new))
            ctx.aivat_active_ch_i = int(np.max(ctx.act_k_new)) if ctx.act_k_new.size > 0 else 0
        else:
            ctx.g_xtx = ctx.gp[: ctx.d_vr2 * ctx.d_vr2].reshape(ctx.d_vr2, ctx.d_vr2)
            ctx.g_xty = ctx.gp[ctx.d_vr2 * ctx.d_vr2 : ctx.d_vr2 * ctx.d_vr2 + ctx.d_vr2]
            ctx.g_cnt = float(ctx.gp[ctx.d_vr2 * ctx.d_vr2 + ctx.d_vr2])
            ctx.aivat_vr_factor_f = float(ctx.gp[ctx.d_vr2 * ctx.d_vr2 + ctx.d_vr2 + 1])
            ctx.aivat_w_l2_f, ctx.aivat_active_ch_i = self._vr2_estimator.update_from_gram(
                ctx.g_xtx, ctx.g_xty, ctx.g_cnt
            )
            if self._use_vr3_aux:
                ctx.gp_off = ctx.d_vr2 * ctx.d_vr2 + ctx.d_vr2 + 2
                if ctx.gp.size >= ctx.gp_off + 4:
                    ctx.cov_ch_f = float(ctx.gp[ctx.gp_off])
                    ctx.var_ch_f = float(ctx.gp[ctx.gp_off + 1])
                    ctx.cov_st_f = float(ctx.gp[ctx.gp_off + 2])
                    ctx.var_st_f = float(ctx.gp[ctx.gp_off + 3])
                    ctx.gp_off += 4
                    if hasattr(self._vr2_estimator, "update_oos_shrinkage"):
                        self._vr2_estimator.update_oos_shrinkage(
                            ctx.cov_ch_f, ctx.var_ch_f, ctx.cov_st_f, ctx.var_st_f
                        )
                    if self._use_vr3_otb and ctx.gp.size >= ctx.gp_off + 11 * 11 + 11 + 1:
                        ctx.st_xtx = ctx.gp[ctx.gp_off : ctx.gp_off + 121].reshape(11, 11)
                        ctx.st_xty = ctx.gp[ctx.gp_off + 121 : ctx.gp_off + 132]
                        ctx.st_cnt = float(ctx.gp[ctx.gp_off + 132])
                        if hasattr(self._vr2_estimator, "update_state_from_gram"):
                            self._vr2_estimator.update_state_from_gram(
                                ctx.st_xtx, ctx.st_xty, ctx.st_cnt
                            )
            if (
                self._vr2_estimator.imag_deal_m > 0
                and ctx.imag_ch_idx != VR2_AIVAT_CHANNELS
                and ctx.d_vr2 > ctx.imag_ch_idx
                and float(self._vr2_estimator.G[ctx.imag_ch_idx, ctx.imag_ch_idx]) <= 1.0e-12
            ):
                self._vr2_estimator.w_lag[ctx.imag_ch_idx] = np.float32(
                    self._vr2_estimator.init_w_ch20
                )
        ctx.aivat_ms += (time.perf_counter() - ctx.t_solve0) * 1000.0
    else:
        ctx.vr2_gram_pack_d = None
        ctx.ch20_std_d = None
