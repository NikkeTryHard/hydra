from __future__ import annotations

import time

import jax
import numpy as np

from ..league_metrics_helpers import _put_one, _put_tuple
from ..raw_unpack_split import _prefetch_d2h
from .state import GenerationState


def apply_vr2_and_imag_deals(self, ctx: GenerationState) -> None:
    if (
        self._use_imag_deal
        and self._imag_deal_val_chunk is not None
        and self._imag_ch20_scatter_add is not None
    ):
        ctx.t_im0 = time.perf_counter()
        ctx.imag_seed = (int(self.seed) ^ 0x1A6DEA1 ^ (int(ctx.gen) * 0x9E3779B97F4A7C15)) & (
            (1 << 64) - 1
        )
        ctx.imag_dict = ctx.pool.materialize_captured_imag_deals(
            imag_deal_m=ctx.rl_cfg.imag_deal_m,
            seed=ctx.imag_seed,
            include_real=True,
        )
        ctx.n_imag = int(ctx.imag_dict["n_imag"])
        ctx.aivat_n_imag_kyoku = int(ctx.imag_dict["n_kyoku"])
        if ctx.n_imag > 0 and ctx.aivat_n_imag_kyoku > 0:
            ctx.cb = self._imag_chunk_b
            if ctx.privq_ema_boot_f is None:
                ctx.privq_ema_boot_f = self._with_privq_boot_infer(ctx.state.privq_ema)
            ctx.tok_im = ctx.imag_dict["tok_pub_pad128_u16"]
            ctx.priv_im = ctx.imag_dict["priv_extra_u16"]
            ctx.ev_im = ctx.imag_dict["events_u32"]
            ctx.el_im = np.asarray(ctx.imag_dict["event_lens"], dtype=np.int32)
            ctx.seat_im = np.asarray(ctx.imag_dict["seat_ids"], dtype=np.int32)
            ctx.ext_im = (
                ctx.imag_dict["tok_ext_u16"]
                if (self._has_tok_ext and "tok_ext_u16" in ctx.imag_dict)
                else None
            )
            ctx.c_im = np.asarray(ctx.imag_dict["cohort_ids"], dtype=np.int32)
            ctx.t_im = np.asarray(ctx.imag_dict["tick_ids"], dtype=np.int32)
            ctx.g_im = np.asarray(ctx.imag_dict["game_ids"], dtype=np.int32)
            ctx.d_im = np.asarray(ctx.imag_dict["draw_idx"], dtype=np.int32)
            ctx.u4_seat_im = None
            ctx.u4_seat_pad = None
            if (
                self._use_multi_utility
                and (ctx.prof_seat_all_host is not None)
                and (self._mu_u4_table_np is not None)
            ):
                ctx.imag_prof_n4 = ctx.prof_seat_all_host[
                    ctx.c_im, ctx.t_im, ctx.g_im
                ]  # [n_imag, 4]
                self._stamp_multi_utility_views(
                    ctx.imag_dict,
                    ctx.imag_prof_n4,
                    actor_seat=ctx.seat_im,
                    n_rows=ctx.n_imag,
                    stamp_priv=True,
                )
                ctx.u4_seat_im = self._mu_u4_table_np[ctx.imag_prof_n4].astype(
                    np.float32, copy=False
                )
                ctx.u4_seat_pad = np.broadcast_to(self.u4_np[None, None, :], (ctx.cb, 4, 4)).copy()
            ctx.flat_idx_all = ((ctx.c_im * ctx.T + ctx.t_im) * ctx.Bc + ctx.g_im).astype(
                np.int32, copy=False
            )
            ctx.w_real = np.float32(-float(ctx.rl_cfg.gamma))
            ctx.w_imag = np.float32(float(ctx.rl_cfg.gamma) / float(ctx.rl_cfg.imag_deal_m))
            ctx.row_w_all = np.where(ctx.d_im == 0, ctx.w_real, ctx.w_imag).astype(np.float32)
            ctx.oob_flat = np.int32(ctx.C * ctx.T * ctx.Bc)
            ctx.fidx_pad = np.full((ctx.cb,), ctx.oob_flat, dtype=np.int32)
            ctx.rw_pad = np.zeros((ctx.cb,), dtype=np.float32)
            ctx.ch20_acc_d = self._get_zero_ch20_d()
            for _omp_loop_41 in range(0, ctx.n_imag, ctx.cb):
                ctx.off = _omp_loop_41
                ctx.take = min(ctx.cb, ctx.n_imag - ctx.off)
                if ctx.take == ctx.cb:
                    ctx.c_raw = (
                        ctx.tok_im[ctx.off : ctx.off + ctx.cb],
                        ctx.priv_im[ctx.off : ctx.off + ctx.cb],
                        ctx.ev_im[ctx.off : ctx.off + ctx.cb],
                        ctx.el_im[ctx.off : ctx.off + ctx.cb],
                        ctx.seat_im[ctx.off : ctx.off + ctx.cb],
                    )
                    if ctx.ext_im is not None:
                        ctx.c_raw = ctx.c_raw + (ctx.ext_im[ctx.off : ctx.off + ctx.cb],)
                    if ctx.u4_seat_im is not None:
                        ctx.c_raw = ctx.c_raw + (ctx.u4_seat_im[ctx.off : ctx.off + ctx.cb],)
                    ctx.fidx_c = ctx.flat_idx_all[ctx.off : ctx.off + ctx.cb]
                    ctx.rw_c = ctx.row_w_all[ctx.off : ctx.off + ctx.cb]
                else:
                    ctx.pbufs = self._get_imag_pad_bufs()
                    ctx.pb_tok, ctx.pb_priv, ctx.pb_ev, ctx.pb_el, ctx.pb_seat = ctx.pbufs[:5]
                    ctx.pb_tok[: ctx.take] = ctx.tok_im[ctx.off : ctx.off + ctx.take]
                    ctx.pb_tok[ctx.take :] = 0
                    ctx.pb_priv[: ctx.take] = ctx.priv_im[ctx.off : ctx.off + ctx.take]
                    ctx.pb_priv[ctx.take :] = 0
                    ctx.pb_ev[: ctx.take] = ctx.ev_im[ctx.off : ctx.off + ctx.take]
                    ctx.pb_ev[ctx.take :] = 0
                    ctx.pb_el[: ctx.take] = ctx.el_im[ctx.off : ctx.off + ctx.take]
                    ctx.pb_el[ctx.take :] = 0
                    ctx.pb_seat[: ctx.take] = ctx.seat_im[ctx.off : ctx.off + ctx.take]
                    ctx.pb_seat[ctx.take :] = 0
                    if ctx.ext_im is not None and len(ctx.pbufs) >= 6:
                        ctx.pb_ext = ctx.pbufs[5]
                        ctx.pb_ext[: ctx.take] = ctx.ext_im[ctx.off : ctx.off + ctx.take]
                        ctx.pb_ext[ctx.take :] = 0
                        ctx.c_raw = (
                            ctx.pb_tok,
                            ctx.pb_priv,
                            ctx.pb_ev,
                            ctx.pb_el,
                            ctx.pb_seat,
                            ctx.pb_ext,
                        )
                    else:
                        ctx.c_raw = (
                            ctx.pb_tok,
                            ctx.pb_priv,
                            ctx.pb_ev,
                            ctx.pb_el,
                            ctx.pb_seat,
                        )
                    if ctx.u4_seat_im is not None and ctx.u4_seat_pad is not None:
                        ctx.u4_seat_pad[: ctx.take] = ctx.u4_seat_im[ctx.off : ctx.off + ctx.take]
                        ctx.u4_seat_pad[ctx.take :] = self.u4_np[None, None, :]
                        ctx.c_raw = ctx.c_raw + (ctx.u4_seat_pad,)
                    ctx.fidx_pad[: ctx.take] = ctx.flat_idx_all[ctx.off : ctx.off + ctx.take]
                    ctx.fidx_pad[ctx.take :] = ctx.oob_flat
                    ctx.rw_pad[: ctx.take] = ctx.row_w_all[ctx.off : ctx.off + ctx.take]
                    ctx.rw_pad[ctx.take :] = 0.0
                    ctx.fidx_c = ctx.fidx_pad
                    ctx.rw_c = ctx.rw_pad
                ctx.dev_all = _put_tuple(ctx.c_raw + (ctx.fidx_c, ctx.rw_c), self._sharding)
                ctx.c_dev = ctx.dev_all[:-2]
                ctx.fidx_d, ctx.rw_d = ctx.dev_all[-2], ctx.dev_all[-1]
                if ctx.u4_seat_im is not None and ctx.ext_im is None:
                    ctx.v_d = self._imag_deal_val_chunk(
                        ctx.privq_ema_boot_f, *ctx.c_dev[:5], None, ctx.c_dev[5]
                    )
                else:
                    ctx.v_d = self._imag_deal_val_chunk(ctx.privq_ema_boot_f, *ctx.c_dev)
                ctx.ch20_acc_d = self._imag_ch20_scatter_add(
                    ctx.ch20_acc_d, ctx.v_d, ctx.fidx_d, ctx.rw_d
                )
            ctx.ch20_d = ctx.ch20_acc_d
            if self._imag_ch20_std is not None:
                ctx.ch20_std_d = self._imag_ch20_std(
                    ctx.ch20_d,
                    _put_one(np.float32(4 * ctx.aivat_n_imag_kyoku), self._sharding),
                )
                _prefetch_d2h(ctx.ch20_std_d)
        else:
            ctx.ch20_d = self._get_zero_ch20_d()
        ctx.t_imag_host_s = time.perf_counter() - ctx.t_im0
    ctx.vr2_gram_pack_d = None
    ctx.sweep_adv_mean_d = ctx.adv_mean_d
    if self._use_vr2:
        assert self._vr2_apply_and_gram is not None and ctx.vr2_pre_dev is not None
        ctx.t_vr2_0 = time.perf_counter()
        ctx.dch20_d, ctx.w_lag_d, ctx.vr2_aq_d, ctx.vr2_cs_d = ctx.vr2_pre_dev
        ctx.has_vr3_extra_call = bool(
            (ctx.opp_cv4_cat_tb_d is not None)
            or (self._use_vr3_draw_cv37 and ctx.draw_cv37_tb_d is not None)
            or self._use_vr3_otb
            or self._use_vr3_oos_shrink
        )
        if ctx.has_vr3_extra_call:
            ctx.w_st_in_d = (
                _put_one(self._vr2_estimator.w_state_lag.copy(), self._sharding)
                if (self._use_vr3_otb and self._vr2_estimator.w_state_lag is not None)
                else None
            )
            ctx.g_ch_lag_d = (
                _put_one(
                    np.float32(getattr(self._vr2_estimator, "gamma_chance_lag", 1.0)),
                    self._sharding,
                )
                if self._use_vr3_oos_shrink
                else None
            )
            ctx.g_st_lag_d = (
                _put_one(
                    np.float32(getattr(self._vr2_estimator, "gamma_state_lag", 1.0)),
                    self._sharding,
                )
                if self._use_vr3_oos_shrink
                else None
            )
            ctx.vr2_tail_args = (
                ctx.gae_lam_inter_d if self._use_decoupled_gae_inter else None,
                ctx.outcomes_tb.u4_seat_prof_id if self._use_vr2_by_profile else None,
                ctx.opp_cv4_cat_tb_d,
                ctx.draw_cv37_tb_d if self._use_vr3_draw_cv37 else None,
                ctx.v_state_all if self._use_vr3_otb else None,
                ctx.w_st_in_d,
                ctx.g_ch_lag_d,
                ctx.g_st_lag_d,
            )
        else:
            ctx.vr2_tail_args = (
                (
                    ctx.gae_lam_inter_d if self._use_decoupled_gae_inter else None,
                    ctx.outcomes_tb.u4_seat_prof_id,
                )
                if self._use_vr2_by_profile
                else ((ctx.gae_lam_inter_d,) if self._use_decoupled_gae_inter else ())
            )
        ctx.vr2_out = self._vr2_apply_and_gram(
            ctx.adv_all,
            ctx.pkts_all,
            ctx.ch_local_all,
            ctx.old_all,
            ctx.q_all,
            ctx.hero_all,
            ctx.outcomes_tb.term_done,
            ctx.outcomes_tb.kyoku_done,
            ctx.dch20_d,
            ctx.w_lag_d,
            ctx.vr2_aq_d,
            ctx.vr2_cs_d,
            ctx.outcomes_tb.crn_key if ctx.use_crn_key else None,
            ctx.outcomes_tb.crn_beta_lag if ctx.use_crn_key else None,
            ctx.ch20_d if self._use_imag_deal else None,
            ctx.outcomes_tb.kyoku_vgrp_rp_abs if ctx.use_vgrp else None,
            *ctx.vr2_tail_args,
        )
        if ctx.use_crn_key:
            (
                ctx.adv_all,
                ctx.adv_mean_d,
                ctx.adv_std_d,
                ctx.vr2_gram_pack_d,
                ctx.crn_beta_d,
                ctx.crn_match_d,
                ctx.crn_num_d,
                ctx.crn_den_d,
            ) = ctx.vr2_out
        else:
            ctx.adv_all, ctx.adv_mean_d, ctx.adv_std_d, ctx.vr2_gram_pack_d = ctx.vr2_out
        _prefetch_d2h(ctx.vr2_gram_pack_d)
        ctx.dch20_d = None
        ctx.ch20_d = None
        ctx.w_lag_d = None
        ctx.vr2_aq_d = None
        ctx.vr2_cs_d = None
        ctx.vr2_pre_dev = None
        ctx.aivat_ms = (time.perf_counter() - ctx.t_vr2_0 + ctx.t_imag_host_s) * 1000.0
    ctx.vr2_pre_dev = None
    if getattr(self, "_sync_phase_timers", False):
        jax.block_until_ready(ctx.sweep_adv_mean_d)
    ctx.sweep_adv_mean_d = None
    ctx.t_sweep_s = time.perf_counter() - ctx.t_sw0
