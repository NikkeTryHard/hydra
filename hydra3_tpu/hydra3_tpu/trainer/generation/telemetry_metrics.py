from __future__ import annotations

import gc
import math
import time

import numpy as np

from ..league_metrics_helpers import compute_generation_exposure_metrics
from ..misc_helpers import _aggregate_actor_aux_host
from ..raw_unpack_split import _fast_p95
from .state import GenerationState


def build_generation_metrics(self, ctx: GenerationState) -> None:
    ctx.t_critic_s = time.perf_counter() - ctx.t_cr0
    ctx.t_gen_s = time.perf_counter() - ctx.t_gen0
    ctx.decs = ctx.C * ctx.T * ctx.Bc
    self.total_decisions += ctx.decs
    self.hanchans_total += ctx.cnt_games
    self.kyokus_total += ctx.cnt_kyoku
    ctx.hs = {
        "actor_gn": float(ctx.hs_vec[0]),
        "actor_gn_a": float(ctx.hs_vec[1]),
        "actor_gn_b": float(ctx.hs_vec[2]),
        "actor_nf": bool(ctx.hs_vec[3] > 0.5),
        "privq_gn": float(ctx.hs_vec[4]),
        "privq_gn_a": float(ctx.hs_vec[5]),
        "privq_gn_b": float(ctx.hs_vec[6]),
        "privq_nf": bool(ctx.hs_vec[7] > 0.5),
        "actor_ema_rel_diff": float(ctx.hs_vec[8]),
        "event_gru_norm": float(ctx.hs_vec[9]),
        "dw1_cos_init": float(ctx.hs_vec[10]),
        "dw2_cos_init": float(ctx.hs_vec[11]),
        "actor_aux": {},
        "opd_buf_aux": {},
        "crit_aux": {},
        "tv_aux": {},
        "tv_unif_aux": {},
        "fork_aux": {},
    }
    ctx.v_pos = 12
    if ctx.has_cstar_stats:
        ctx.hs["cstar_num4"] = ctx.hs_vec[ctx.v_pos : ctx.v_pos + 4].copy()
        ctx.v_pos += 4
        ctx.hs["cstar_den4"] = ctx.hs_vec[ctx.v_pos : ctx.v_pos + 4].copy()
        ctx.v_pos += 4
    ctx.raw_actor_aux_steps = [{} for _ in range(ctx.n_actor_aux_steps)]
    for _omp_loop_56 in ctx.extra_spec:
        (ctx.dst_k, ctx.sub_k) = _omp_loop_56
        ctx.val_f = float(ctx.hs_vec[ctx.v_pos])
        ctx.v_pos += 1
        if ctx.dst_k == "actor_aux_step":
            assert ctx.sub_k is not None
            ctx.step_s, ctx.key_s = ctx.sub_k.split(":", 1)
            ctx.raw_actor_aux_steps[int(ctx.step_s)][ctx.key_s] = ctx.val_f
        elif ctx.sub_k is None:
            ctx.hs[ctx.dst_k] = ctx.val_f
        else:
            ctx.hs[ctx.dst_k][ctx.sub_k] = ctx.val_f
    ctx.hs["actor_aux"] = _aggregate_actor_aux_host(
        ctx.raw_actor_aux_steps,
        ppo_epochs=ctx.rl_cfg.ppo_epochs,
        num_minibatches=ctx.n_mb,
    )
    if ctx.run_tv_unif:
        ctx.hs["tv_unif_aux"] = {
            "tv_q_mse": float(ctx.hs_vec[ctx.v_pos]),
            "tv_q_rk4_ce": float(ctx.hs_vec[ctx.v_pos + 1]),
            "tv_v_rk4_ce": float(ctx.hs_vec[ctx.v_pos + 2]),
        }
    if "crn_loo_num" in ctx.hs and "crn_loo_den" in ctx.hs:
        ctx.crn_n = float(ctx.hs["crn_loo_num"])
        ctx.crn_d = float(ctx.hs["crn_loo_den"])
        if math.isfinite(ctx.crn_n) and math.isfinite(ctx.crn_d) and ctx.crn_d > 1.0e-8:
            if not self._ema_crn_inited:
                self._ema_crn_num = ctx.crn_n
                self._ema_crn_den = ctx.crn_d
                self._ema_crn_inited = True
            else:
                self._ema_crn_num = 0.85 * self._ema_crn_num + 0.15 * ctx.crn_n
                self._ema_crn_den = 0.85 * self._ema_crn_den + 0.15 * ctx.crn_d
            if self._ema_crn_den > 1.0e-8:
                self._crn_loo_beta_lag = float(
                    np.clip(self._ema_crn_num / self._ema_crn_den, -3.0, 1.0)
                )
    if self._use_qboost_4seat and ("opp_cv_cov" in ctx.hs) and ("opp_cv_var" in ctx.hs):
        ctx.oc_cov = float(ctx.hs["opp_cv_cov"])
        ctx.oc_var = float(ctx.hs["opp_cv_var"])
        if math.isfinite(ctx.oc_cov) and math.isfinite(ctx.oc_var) and ctx.oc_var > 1.0e-12:
            if not self._ema_cstar_opp_inited:
                self._ema_cstar_opp_cov = ctx.oc_cov
                self._ema_cstar_opp_var = ctx.oc_var
                self._ema_cstar_opp_inited = True
            else:
                self._ema_cstar_opp_cov = 0.85 * self._ema_cstar_opp_cov + 0.15 * ctx.oc_cov
                self._ema_cstar_opp_var = 0.85 * self._ema_cstar_opp_var + 0.15 * ctx.oc_var
            self._cstar_opp = float(
                np.clip(
                    -self._ema_cstar_opp_cov / (self._ema_cstar_opp_var + 1.0e-8),
                    0.0,
                    1.0,
                )
            )
    ctx.cstar_pool_f = 1.0
    if ctx.rl_cfg.adaptive_dr_cstar and ("cstar_num4" in ctx.hs) and ("cstar_den4" in ctx.hs):
        # TETHER Empirical-Bayes ratio-of-EMAs (1:1 CUDA update_tether_eb_cstar parity:
        # strict den4 > 1e-12 guard freezes empty categories instead of 0.85x decaying them!)
        ctx.num4 = np.asarray(ctx.hs["cstar_num4"], dtype=np.float64)
        ctx.den4 = np.asarray(ctx.hs["cstar_den4"], dtype=np.float64)
        ctx.active_cat = np.isfinite(ctx.num4) & np.isfinite(ctx.den4) & (ctx.den4 > 1.0e-12)
        for _omp_loop_57 in range(4):
            ctx.k_c = _omp_loop_57
            if ctx.active_cat[ctx.k_c]:
                if not self._ema_cstar_has[ctx.k_c]:
                    self._ema_cstar_num[ctx.k_c] = float(ctx.num4[ctx.k_c])
                    self._ema_cstar_den[ctx.k_c] = float(ctx.den4[ctx.k_c])
                    self._ema_cstar_has[ctx.k_c] = True
                else:
                    self._ema_cstar_num[ctx.k_c] = 0.85 * self._ema_cstar_num[
                        ctx.k_c
                    ] + 0.15 * float(ctx.num4[ctx.k_c])
                    self._ema_cstar_den[ctx.k_c] = 0.85 * self._ema_cstar_den[
                        ctx.k_c
                    ] + 0.15 * float(ctx.den4[ctx.k_c])
        self._ema_cstar_inited = bool(np.any(self._ema_cstar_has))
        ctx.has_valid = self._ema_cstar_has & (self._ema_cstar_den > 1.0e-12)
        ctx.active_k = int(np.sum(ctx.has_valid))
        ctx.tot_den = float(np.sum(self._ema_cstar_den[ctx.has_valid])) if ctx.active_k > 0 else 0.0
        if ctx.active_k > 0 and ctx.tot_den > 1.0e-12:
            ctx.tot_num = float(np.sum(self._ema_cstar_num[ctx.has_valid]))
            ctx.cstar_pool_f = float(np.clip(ctx.tot_num / ctx.tot_den, 0.0, 1.0))
            ctx.d0 = 0.05 * (ctx.tot_den / float(ctx.active_k))
            ctx.c_eb = np.where(
                ctx.has_valid,
                np.clip(
                    (self._ema_cstar_num + ctx.d0 * ctx.cstar_pool_f)
                    / np.maximum(self._ema_cstar_den + ctx.d0, 1.0e-30),
                    0.0,
                    1.0,
                ),
                ctx.cstar_pool_f,
            )
            self._cstar_cat_np = ctx.c_eb.astype(np.float32)
    ctx.adv_mean_f = float(ctx.hs["adv_mean"])
    ctx.adv_std_f = float(ctx.hs["adv_std"])
    ctx.agn_f = float(ctx.hs["actor_gn"])
    ctx.agna_f = float(ctx.hs["actor_gn_a"])
    ctx.agnb_f = float(ctx.hs["actor_gn_b"])
    ctx.cgn_f = float(ctx.hs["privq_gn"])
    ctx.cgna_f = float(ctx.hs["privq_gn_a"])
    ctx.cgnb_f = float(ctx.hs["privq_gn_b"])
    ctx.anf_b = bool(ctx.hs["actor_nf"])
    ctx.cnf_b = bool(ctx.hs["privq_nf"])
    ctx.gen_ms_f = ctx.t_gen_s * 1000.0
    self._win_gen_ms.append(ctx.gen_ms_f)
    self._win_agn.append(ctx.agn_f)
    self._win_cgn.append(ctx.cgn_f)
    ctx.metrics = {
        "gen": float(ctx.gen),
        "decisions": float(ctx.decs),
        "decisions_per_sec": float(ctx.decs) / max(ctx.t_gen_s, 1.0e-9),
        "from_scratch": False,
        "gen_s": ctx.t_gen_s,
        "gen_ms": ctx.gen_ms_f,
        "gen_ms_p95": _fast_p95(self._win_gen_ms),
        "rollout_s": ctx.t_roll_s,
        "rollout_ms": ctx.t_roll_s * 1000.0,
        "roll_host_d2h_ms": ctx.t_roll_host_d2h_s * 1000.0,
        "roll_host_tv_ms": ctx.t_roll_host_tv_s * 1000.0,
        "roll_host_stage_join_ms": ctx.t_roll_host_stage_join_s * 1000.0,
        "roll_host_step_cpp_ms": ctx.t_roll_host_step_cpp_s * 1000.0,
        "roll_host_pack_cpp_ms": ctx.t_roll_host_pack_cpp_s * 1000.0,
        "roll_host_h2d_submit_ms": ctx.t_roll_host_h2d_submit_s * 1000.0,
        "sweep_gae_s": ctx.t_sweep_s,
        "sweep_gae_ms": ctx.t_sweep_s * 1000.0,
        "fork_s": ctx.t_fork_s,
        "fork_ms": ctx.t_fork_s * 1000.0,
        "actor_upd_s": ctx.t_actor_s,
        "ppo_ms": ctx.t_actor_s * 1000.0,
        "critic_upd_s": ctx.t_critic_s,
        "critic_ms": ctx.t_critic_s * 1000.0,
        "actor_lr": float(ctx.sched["actor_lr"]) * float(ctx.actor_lr_mult_used),
        "critic_lr": float(ctx.sched["critic_lr"]),
        "alpha_q": float(ctx.sched["alpha_q"]),
        "ent_scale": float(ctx.sched["ent_scale"]),
        "kl_unif": float(ctx.sched["kl_unif"]),
        "kl_unif_fwd_scale": float(ctx.sched["kl_unif_fwd_scale"]),
        "kl_ema_beta": float(ctx.sched["kl_ema_beta"]),
        "reading_target_weight": float(ctx.sched["reading_target_weight"]),
        "kl_old_beta": float(ctx.rl_cfg.kl_old_beta),
        "gae_lam_inter": float(ctx.sched["gae_lam_inter"]),
        "pion_active": 1.0 if ctx.pion_act_now else 0.0,
        "hb_active": 1.0 if ctx.hb_act_now else 0.0,
        **(
            {"v73_new_layer_lr_mult": float(ctx.sched["v73_new_layer_lr_mult"])}
            if self._has_tok_ext
            else {}
        ),
        "adv_mean": ctx.adv_mean_f,
        "adv_std": ctx.adv_std_f,
        "ep0_init_kl": float(ctx.hs["ep0_init_kl"]),
        "actor_grad_norm": ctx.agn_f,
        "actor_grad_norm_a": ctx.agna_f,
        "actor_grad_norm_b": ctx.agnb_f,
        "actor_grad_norm_p95": _fast_p95(self._win_agn),
        "critic_grad_norm": ctx.cgn_f,
        "critic_grad_norm_a": ctx.cgna_f,
        "critic_grad_norm_b": ctx.cgnb_f,
        "critic_grad_norm_p95": _fast_p95(self._win_cgn),
        "actor_nonfinite": float(ctx.anf_b),
        "critic_nonfinite": float(ctx.cnf_b),
        "nonfinite": float(ctx.anf_b or ctx.cnf_b),
        "nonfinite_steps": float(ctx.anf_b or ctx.cnf_b),
        "actor_opt_steps": float(self.actor_opt_steps),
        "critic_opt_steps": float(self.critic_opt_steps),
        "tv_opt_steps": float(self.tv_opt_steps),
        "tv_active": 1.0 if ctx.tv_active else 0.0,
        "call_rate": float(ctx.cnt_call_ch) / float(max(ctx.cnt_call_opp, 1)),
        "riichi_rate": float(ctx.cnt_riichi_ch) / float(max(ctx.cnt_riichi_opp, 1)),
        "hero_call_rate": (
            float(ctx.cnt_hero_fuuro_kyoku) / float(max(ctx.cnt_hero_kyoku, 1))
            if ctx.has_kyoku_open_mask
            else min(1.0, float(ctx.cnt_hero_call_ch) / float(max(ctx.cnt_hero_kyoku, 1)))
        ),
        "hero_riichi_rate": float(ctx.cnt_hero_riichi_decl) / float(max(ctx.cnt_hero_kyoku, 1)),
        "hero_dama_win_share": min(
            1.0, float(ctx.cnt_hero_dama_wins) / float(max(ctx.cnt_hero_wins, 1))
        ),
        "hero_dealin_per_kyoku": float(ctx.cnt_hero_dealin) / float(max(ctx.cnt_hero_kyoku, 1)),
        "table_ron_per_kyoku": float(ctx.cnt_ron) / float(max(ctx.cnt_kyoku, 1)),
        "hero_kyokus_done": float(ctx.cnt_hero_kyoku),
        "win_chosen_rate": float(ctx.cnt_win_ch) / float(ctx.decs),
        "win_legal_rate": float(ctx.cnt_win_leg) / float(ctx.decs),
        "win_take_ratio": min(1.0, float(ctx.cnt_win_ch) / float(max(ctx.cnt_win_leg, 1))),
        "dealin_per_kyoku": float(ctx.cnt_ron) / float(max(ctx.cnt_kyoku, 1)),
        "tsumo_per_kyoku": float(ctx.cnt_tsumo) / float(max(ctx.cnt_kyoku, 1)),
        "completed_games": float(ctx.cnt_games),
        "hanchans_done": float(ctx.cnt_games),
        "hanchans_total": float(self.hanchans_total),
        "kyokus_done": float(ctx.cnt_kyoku),
        "kyokus_total": float(self.kyokus_total),
        "replay_gens_fill": float(self._replay_ring.num_gens),
        "ev_trunc_rate": float(ctx.cnt_ev_trunc) / float(max(ctx.decs, 1)),
    }
    if ctx.gen == 1 or (ctx.gen % 10 == 0):
        try:
            ctx.mstats = self.device.memory_stats()
            if isinstance(ctx.mstats, dict):
                if "bytes_in_use" in ctx.mstats:
                    ctx.metrics["tpu_hbm_used_gb"] = float(ctx.mstats["bytes_in_use"]) / float(
                        1024**3
                    )
                if "peak_bytes_in_use" in ctx.mstats:
                    ctx.metrics["tpu_hbm_peak_gb"] = float(ctx.mstats["peak_bytes_in_use"]) / float(
                        1024**3
                    )
                bytes_in_use = float(ctx.mstats.get("bytes_in_use") or 0.0)
                bytes_limit = float(ctx.mstats.get("bytes_limit") or 0.0)
                if bytes_limit > 0.0 and bytes_in_use > 0.55 * bytes_limit:
                    used_gb = bytes_in_use / float(1024**3)
                    lim_gb = bytes_limit / float(1024**3)
                    print(
                        f"[HBM-GUARD] gen={ctx.gen} bytes_in_use={used_gb:.2f}GiB "
                        f"({100.0 * bytes_in_use / bytes_limit:.1f}%) > 55% of limit "
                        f"({lim_gb:.2f}GiB); running gc.collect()",
                        flush=True,
                    )
                    gc.collect()
        except (AttributeError, NotImplementedError, RuntimeError):
            ctx.mstats = None
    if self._tv_ring is not None:
        ctx.metrics["tv_ring_fill"] = float(self._tv_ring.v_fill)
        ctx.metrics["tv_heldout_fill"] = float(self._tv_ring.u_fill)
        ctx.metrics["tv_verified_gen"] = float(ctx.tv_verified_this_gen)
        ctx.metrics["tv_verified_per_gen"] = float(ctx.tv_verified_this_gen)
        ctx.metrics["tv_verified_total"] = float(self._tv_ring.verified_total)
        ctx.metrics["tv_train_committed_total"] = float(self._tv_ring.v_committed_total)
        ctx.metrics["tv_heldout_committed_total"] = float(self._tv_ring.u_committed_total)
    for _omp_loop_58 in ctx.hs["actor_aux"].items():
        (ctx.k, ctx.v) = _omp_loop_58
        ctx.metrics[ctx.k if "/" in ctx.k else f"actor/{ctx.k}"] = float(ctx.v)
    for _omp_loop_59 in ctx.hs["crit_aux"].items():
        (ctx.k, ctx.v) = _omp_loop_59
        ctx.metrics[f"critic/{ctx.k}"] = float(ctx.v)
    for _omp_loop_60 in ctx.hs["tv_aux"].items():
        (ctx.k, ctx.v) = _omp_loop_60
        ctx.metrics[f"tv/{ctx.k}"] = float(ctx.v)
    for _omp_loop_61 in ctx.hs["tv_unif_aux"].items():
        (ctx.k, ctx.v) = _omp_loop_61
        ctx.metrics[f"tv_unif/{ctx.k}"] = float(ctx.v)
    for _omp_loop_62 in ctx.hs["fork_aux"].items():
        (ctx.k, ctx.v) = _omp_loop_62
        ctx.metrics[ctx.k] = float(ctx.v)
    if "fork_valid_n" in ctx.metrics:
        self.total_fork_pairs += round(ctx.metrics["fork_valid_n"])
        ctx.metrics["fork_pairs"] = float(self.total_fork_pairs)
        ctx.metrics["valid_forks_per_mdec"] = (
            float(self.total_fork_pairs) * 1.0e6 / float(max(self.total_decisions, 1))
        )
        ctx.metrics["fork_prism_forced_frac"] = (
            float(self._last_fork_prism_forced_frac) if ctx.rl_cfg.fork_prism_regime_splits else 0.0
        )
    if ctx.use_asi_ppi:
        ctx.metrics["fork_asi_ess"] = float(ctx.fork_asi_ess)
    for _omp_loop_63 in range(4):
        ctx.k_cat = _omp_loop_63
        ctx.metrics[f"cstar_cat_{ctx.k_cat}"] = float(self._cstar_cat_np[ctx.k_cat])
    ctx.metrics["cstar_pool"] = float(ctx.cstar_pool_f)
    if self._use_qboost_4seat:
        ctx.metrics["cstar_opp"] = float(self._cstar_opp)
        ctx.metrics["opp_cv_scale"] = float(ctx.opp_cv_scale_cur)
    ctx.metrics["actor_ema_rel_diff"] = float(ctx.hs["actor_ema_rel_diff"])
    ctx.metrics["event_gru_norm"] = float(ctx.hs["event_gru_norm"])
    ctx.metrics["dw1_cos_init"] = float(ctx.hs["dw1_cos_init"])
    ctx.metrics["dw2_cos_init"] = float(ctx.hs["dw2_cos_init"])
    ctx.metrics["actor_stepped"] = 1.0 if ctx.actor_stepped else 0.0
    ctx.metrics["clip_lo"] = float(ctx.sched["clip_lo"])
    ctx.metrics["clip_hi"] = float(ctx.sched["clip_hi"])
    ctx.metrics["crn_group"] = float(ctx.rl_cfg.crn_group)
    if "crn_loo_beta" in ctx.hs:
        ctx.metrics["crn_loo_beta"] = float(ctx.hs["crn_loo_beta"])
        ctx.metrics["crn_loo_match_frac"] = float(ctx.hs["crn_loo_match_frac"])
    if self._use_vr2 and self._vr2_estimator is not None:
        ctx.metrics["aivat_w_l2"] = float(ctx.aivat_w_l2_f)
        ctx.metrics["aivat_vr_factor"] = float(ctx.aivat_vr_factor_f)
        ctx.metrics["aivat_ch20_std"] = float(ctx.aivat_ch20_std)
        ctx.metrics["aivat_n_imag_kyoku"] = float(ctx.aivat_n_imag_kyoku)
        ctx.metrics["aivat_ms"] = float(ctx.aivat_ms)
        ctx.metrics["aivat_active_ch"] = float(ctx.aivat_active_ch_i)
        ctx.imag_m_idx = int(self._aivat_base_ch)
        ctx.metrics["aivat_w_ch20"] = (
            float(np.mean(self._vr2_w_lag_k[:, ctx.imag_m_idx]))
            if (self._use_vr2_by_profile and self._vr2_w_lag_k is not None)
            else float(self._vr2_estimator.w_lag[ctx.imag_m_idx])
        )
    ctx.metrics["actor_ema_beta"] = float(ctx.sched["actor_ema_beta"])
    if self._s34_archive is not None:
        ctx.metrics["s34_archive_fill"] = float(self._s34_archive.fill)
        ctx.metrics["s34_replayed_gen"] = float(ctx.s34_replayed_gen)
    if ctx.use_league and self._seat_hero_mask is not None:
        ctx.opp_cnt_all = np.concatenate(
            [np.sum(~hm, axis=-1) for hm in self._seat_hero_mask], axis=0
        )
        ctx.metrics["league_1v3_frac"] = float(np.mean(ctx.opp_cnt_all == 3))
        ctx.metrics["league_opp_frac"] = float(np.mean(ctx.opp_cnt_all) / 4.0)
        ctx.metrics["league_mid_hanchan_scrambles"] = float(self._league_mid_hanchan_scrambles)
        if ctx.table_type_all_host is not None:
            ctx.active_exp_mask = ctx.hero_all_host & (ctx.lc_all_host >= 2)
            ctx.metrics.update(
                compute_generation_exposure_metrics(
                    ctx.table_type_all_host,
                    ctx.active_exp_mask,
                    table_probs=ctx.probs_eff_gen,
                    all_seat_rows=True,
                )
            )
    else:
        ctx.metrics["league_1v3_frac"] = 0.0
        ctx.metrics["league_opp_frac"] = 0.0
        ctx.metrics["league_mid_hanchan_scrambles"] = 0.0
    if "actor/adv_spread_keep_frac" in ctx.metrics:
        ctx.metrics["adv_spread_keep_frac"] = ctx.metrics["actor/adv_spread_keep_frac"]
    ctx.metrics["adv_spread_thr"] = (
        float(ctx.hs["adv_spread_thr"]) if "adv_spread_thr" in ctx.hs else 0.0
    )
    if "actor/entropy" in ctx.metrics:
        ctx.metrics["entropy"] = ctx.metrics["actor/entropy"]
        ctx.metrics["ent_disc"] = ctx.metrics.get("actor/ent_disc", 0.0)
        ctx.metrics["ent_riichi"] = ctx.metrics.get("actor/ent_riichi", 0.0)
        ctx.metrics["ent_meld"] = ctx.metrics.get("actor/ent_meld", 0.0)
        ctx.metrics["ent_other"] = ctx.metrics.get("actor/ent_other", 0.0)
        ctx.metrics["kl_ema"] = ctx.metrics["actor/kl_ema"]
        ctx.metrics["approx_kl"] = ctx.metrics["actor/approx_kl"]
        ctx.metrics["clip_frac"] = ctx.metrics["actor/clip_frac"]
        ctx.metrics["clip_frac_low"] = ctx.metrics.get("actor/clip_frac_low", 0.0)
        ctx.metrics["clip_frac_high"] = ctx.metrics.get("actor/clip_frac_high", 0.0)
        ctx.metrics["dual_clip_frac"] = ctx.metrics.get("actor/dual_clip_frac", 0.0)
        ctx.metrics["ratio_dev_mean"] = ctx.metrics.get("actor/ratio_dev_mean", 0.0)
        self._win_clip.append(ctx.metrics["clip_frac"])
        ctx.metrics["clip_frac_p95"] = _fast_p95(self._win_clip)
    if "actor/loss_reading" in ctx.metrics:
        ctx.metrics["loss_reading"] = ctx.metrics["actor/loss_reading"]
        ctx.metrics["reading_tenpai_bce"] = ctx.metrics.get("actor/reading_tenpai_bce", 0.0)
        ctx.metrics["reading_shanten_ce"] = ctx.metrics.get("actor/reading_shanten_ce", 0.0)
        ctx.metrics["reading_dama_tenpai_bce"] = ctx.metrics.get(
            "actor/reading_dama_tenpai_bce", 0.0
        )
        ctx.metrics["reading_dpts_huber"] = ctx.metrics.get("actor/reading_dpts_huber", 0.0)
        ctx.metrics["reading_rii_wait_bce"] = ctx.metrics.get("actor/reading_rii_wait_bce", 0.0)
    if self._use_cand_target and "actor/loss_cand_target" in ctx.metrics:
        ctx.metrics["loss_cand_target"] = ctx.metrics["actor/loss_cand_target"]
    if "actor/rltt_kl_k1_k2" in ctx.metrics:
        ctx.metrics["rltt_kl_k1_k2"] = ctx.metrics["actor/rltt_kl_k1_k2"]
        ctx.metrics["rltt_early_exit_1e3"] = ctx.metrics.get("actor/rltt_early_exit_1e3", 0.0)
    if "actor/kl_cov_loss" in ctx.metrics:
        ctx.metrics["kl_cov_loss"] = ctx.metrics["actor/kl_cov_loss"]
        ctx.metrics["kl_cov_active_frac"] = ctx.metrics.get("actor/kl_cov_active_frac", 0.0)
        ctx.metrics["kl_cov_pos_cov_mean"] = ctx.metrics.get("actor/kl_cov_pos_cov_mean", 0.0)
    if (
        float(getattr(ctx.rl_cfg, "max_cohort_kl_rollback", 0.0)) > 0.0
        or int(self.kl_rollback_count) > 0
    ):
        ctx.metrics["kl_rollback_count"] = float(self.kl_rollback_count)
        ctx.metrics["kl_rollback_consecutive"] = float(self._consecutive_kl_rollbacks)
        ctx.metrics["kl_rollback_triggered"] = 1.0 if bool(ctx.kl_rollback_triggered) else 0.0
        ctx.metrics["kl_rollback_repeat_halt"] = 1.0 if bool(ctx.kl_rollback_repeat_halt) else 0.0
        ctx.metrics["actor_lr_rollback_mult"] = float(self._actor_lr_rollback_mult)
        ctx.metrics["actor_nonfinite_rolled_back"] = (
            1.0 if bool(ctx.actor_nonfinite_rolled_back) else 0.0
        )
        if bool(ctx.kl_rollback_triggered) and math.isfinite(float(ctx.kl_rollback_val)):
            ctx.metrics["kl_rollback_kl"] = float(ctx.kl_rollback_val)
