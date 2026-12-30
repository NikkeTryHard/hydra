"""Trainer state I/O and checkpoint mixin."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..config import (
    V72ModelConfig,
)
from ..model import ParamsDict
from ..optim import (
    OptState,
    region_a_slice_counts,
)
from ..safetensors_io import (
    CAND_TARGET_KEYS,
    READING_HEAD_KEYS,
    ensure_cand_target_params,
    ensure_reading_head_params,
    ensure_v73_wire_params,
    muon_slice_map,
    v73_wire_param_specs,
)
from .constants_sampling import (
    ACTOR_QPUB_KEYS,
    DRAW_CV37_KEYS,
    _si_f32_to_json,
    ensure_actor_qpub_params,
    ensure_draw_cv37_params,
)
from .init_state import (
    _ensure_opt_v73_keys,
)
from .packets import (
    TrainState,
)


class _StateIOMixin:
    def _ensure_opt_state_compat(self, state: TrainState) -> TrainState:
        """Ensure OptState & Actor/PrivQ params cover v7.3 wire, reading.*, cand_target.*, q_pub, draw_cv37, Region-A AdamW, hyperball_r, and gpa_z."""
        rl_cfg = self.rl_cfg
        need_v73 = self._has_tok_ext
        need_reading = self._use_reading_target
        need_cand_target = self._use_cand_target
        need_qpub = self._use_actor_qpub or bool(
            getattr(self.actor_cfg, "enable_actor_q_pub_rank4", False)
        )
        need_draw_cv37 = self._use_draw_cv37 or bool(
            getattr(self.privq_cfg, "enable_draw_cv37_head", False)
        )
        need_gpa = self._use_actor_gpa
        need_pw = self._use_pion_warmup
        need_hb = bool(rl_cfg.enable_hyperball and self._resolved_opt_mode != "adamw")
        if not (
            need_v73
            or need_reading
            or need_cand_target
            or need_qpub
            or need_draw_cv37
            or need_gpa
            or need_pw
            or need_hb
        ):
            return state

        actor_p = state.actor
        actor_ema = state.actor_ema
        privq_p = state.privq
        privq_ema = state.privq_ema
        if need_v73:

            def _ensure_v73_on_dev(p: ParamsDict, cfg_m: V72ModelConfig) -> ParamsDict:
                v73_keys = tuple(v73_wire_param_specs(cfg_m).keys())
                if all(k in p for k in v73_keys):
                    return p
                upgraded = ensure_v73_wire_params(p, cfg_m)
                return {
                    k: (jax.device_put(v, self._sharding) if (k in v73_keys and k not in p) else v)
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_v73_on_dev(actor_p, self.actor_cfg)
            actor_ema = _ensure_v73_on_dev(actor_ema, self.actor_cfg)
            privq_p = _ensure_v73_on_dev(privq_p, self.privq_cfg)
            privq_ema = _ensure_v73_on_dev(privq_ema, self.privq_cfg)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_v73_on_dev(self._actor_eval_ema, self.actor_cfg)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_v73_on_dev(self._actor_kl_ref, self.actor_cfg)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [
                    _ensure_v73_on_dev(p, self.actor_cfg) for p in self._actor_edm2_emas
                ]

        if need_reading:

            def _ensure_reading_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in READING_HEAD_KEYS):
                    return p
                upgraded = ensure_reading_head_params(p, self.actor_cfg)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in READING_HEAD_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_reading_on_dev(actor_p)
            actor_ema = _ensure_reading_on_dev(actor_ema)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_reading_on_dev(self._actor_eval_ema)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_reading_on_dev(self._actor_kl_ref)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [_ensure_reading_on_dev(p) for p in self._actor_edm2_emas]

        if need_cand_target:

            def _ensure_cand_target_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in CAND_TARGET_KEYS):
                    return p
                upgraded = ensure_cand_target_params(p, self.actor_cfg)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in CAND_TARGET_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_cand_target_on_dev(actor_p)
            actor_ema = _ensure_cand_target_on_dev(actor_ema)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_cand_target_on_dev(self._actor_eval_ema)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_cand_target_on_dev(self._actor_kl_ref)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [
                    _ensure_cand_target_on_dev(p) for p in self._actor_edm2_emas
                ]

        if need_qpub:

            def _ensure_qpub_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in ACTOR_QPUB_KEYS):
                    return p
                upgraded = ensure_actor_qpub_params(p, self.actor_cfg)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in ACTOR_QPUB_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_qpub_on_dev(actor_p)
            actor_ema = _ensure_qpub_on_dev(actor_ema)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_qpub_on_dev(self._actor_eval_ema)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_qpub_on_dev(self._actor_kl_ref)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [_ensure_qpub_on_dev(p) for p in self._actor_edm2_emas]

        if need_draw_cv37:

            def _ensure_draw_cv37_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in DRAW_CV37_KEYS):
                    return p
                upgraded = ensure_draw_cv37_params(p, self.privq_cfg, seed=self.seed + 37)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in DRAW_CV37_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            privq_p = _ensure_draw_cv37_on_dev(privq_p)
            privq_ema = _ensure_draw_cv37_on_dev(privq_ema)

        def _upgrade_one(opt: OptState, params: ParamsDict, cfg: V72ModelConfig) -> OptState:
            changed = False
            mm = opt.muon_m
            am = opt.adam_m
            av = opt.adam_v
            hb_r = opt.hyperball_r
            gpa_z = opt.gpa_z
            if need_v73:
                opt_v73 = _ensure_opt_v73_keys(
                    opt,
                    params,
                    cfg,
                    use_muon=bool(opt.muon_m),
                    pion_warmup_adam=need_pw,
                )
                if opt_v73 is not opt:
                    mm = {
                        k: (jax.device_put(v, self._sharding) if k not in opt.muon_m else v)
                        for k, v in opt_v73.muon_m.items()
                    }
                    am = {
                        k: (jax.device_put(v, self._sharding) if k not in opt.adam_m else v)
                        for k, v in opt_v73.adam_m.items()
                    }
                    av = {
                        k: (jax.device_put(v, self._sharding) if k not in opt.adam_v else v)
                        for k, v in opt_v73.adam_v.items()
                    }
                    changed = True
            if (
                need_reading
                and (not cfg.is_priv_qcritic)
                and any(k in params and k not in am for k in READING_HEAD_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in READING_HEAD_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if (
                need_cand_target
                and (not cfg.is_priv_qcritic)
                and any(k in params and k not in am for k in CAND_TARGET_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in CAND_TARGET_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if (
                need_qpub
                and (not cfg.is_priv_qcritic)
                and any(k in params and k not in am for k in ACTOR_QPUB_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in ACTOR_QPUB_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if (
                need_draw_cv37
                and cfg.is_priv_qcritic
                and any(k in params and k not in am for k in DRAW_CV37_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in DRAW_CV37_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if need_pw:
                slices_k = muon_slice_map(cfg)
                if any(k not in am for k in slices_k if k in params):
                    am = dict(am)
                    av = dict(av)
                    for k in slices_k:
                        if k in params and k not in am:
                            am[k] = jax.device_put(
                                jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                            )
                            av[k] = jax.device_put(
                                jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                            )
                    changed = True
            if need_hb and hb_r is None:
                sl_counts = region_a_slice_counts(cfg, opt_mode=self._resolved_opt_mode)
                hb_r = {
                    k: jax.device_put(jnp.zeros((n_sl,), dtype=jnp.float32), self._sharding)
                    for k, n_sl in sl_counts.items()
                    if k in params
                }
                changed = True
            if need_gpa and (not cfg.is_priv_qcritic):
                if gpa_z is None:
                    gpa_z = {
                        k: jax.device_put(
                            jnp.array(v, dtype=jnp.float32, copy=True), self._sharding
                        )
                        for k, v in params.items()
                    }
                    changed = True
                elif any(k not in gpa_z for k in params):
                    gpa_z = dict(gpa_z)
                    for k, v in params.items():
                        if k not in gpa_z:
                            gpa_z[k] = jax.device_put(
                                jnp.array(v, dtype=jnp.float32, copy=True), self._sharding
                            )
                    changed = True
            if not changed:
                return opt
            return opt._replace(muon_m=mm, adam_m=am, adam_v=av, hyperball_r=hb_r, gpa_z=gpa_z)

        new_a_opt = _upgrade_one(state.actor_opt, actor_p, self.actor_cfg)
        new_q_opt = _upgrade_one(state.privq_opt, privq_p, self.privq_cfg)
        if (
            actor_p is state.actor
            and actor_ema is state.actor_ema
            and privq_p is state.privq
            and privq_ema is state.privq_ema
            and new_a_opt is state.actor_opt
            and new_q_opt is state.privq_opt
        ):
            return state
        return state._replace(
            actor=actor_p,
            actor_ema=actor_ema,
            actor_opt=new_a_opt,
            privq=privq_p,
            privq_ema=privq_ema,
            privq_opt=new_q_opt,
        )

    def export_trainer_state(self) -> dict[str, Any]:
        """Serialize trainer scalar/EMA/league counters for preemption-proof resume."""
        out: dict[str, Any] = {
            "actor_opt_steps": int(self.actor_opt_steps),
            "critic_opt_steps": int(self.critic_opt_steps),
            "tv_opt_steps": int(self.tv_opt_steps),
            "kl_rollback_count": int(self.kl_rollback_count),
            "consecutive_kl_rollbacks": int(self._consecutive_kl_rollbacks),
            "actor_lr_rollback_mult": float(self._actor_lr_rollback_mult),
            "total_fork_pairs": int(self.total_fork_pairs),
            "total_decisions": int(self.total_decisions),
            "hanchans_total": int(self.hanchans_total),
            "kyokus_total": int(self.kyokus_total),
            "cstar_cat": [float(x) for x in self._cstar_cat_np.tolist()],
            "ema_cstar_num": [float(x) for x in self._ema_cstar_num.tolist()],
            "ema_cstar_den": [float(x) for x in self._ema_cstar_den.tolist()],
            "ema_cstar_has": [bool(x) for x in self._ema_cstar_has.tolist()],
            "ema_cstar_inited": bool(np.any(self._ema_cstar_has)),
            "crn_loo_beta_lag": float(self._crn_loo_beta_lag),
            "ema_crn_num": float(self._ema_crn_num),
            "ema_crn_den": float(self._ema_crn_den),
            "ema_crn_inited": bool(self._ema_crn_inited),
            "cohort_cur_opp_slot": [int(p[0]) for p in self._cohort_palette],
            "cohort_palette": [[int(a), int(b), int(c)] for (a, b, c) in self._cohort_palette],
            "cohort_palette_probs": [
                [float(a), float(b), float(c)] for (a, b, c) in self._cohort_palette_probs
            ],
            "cohort_last_rot_gen": [int(x) for x in self._cohort_last_rot_gen],
            "league_was_active": bool(self._league_was_active),
            "league_mid_hanchan_scrambles": int(self._league_mid_hanchan_scrambles),
            "last_kl_ref_gen": int(self._last_kl_ref_gen),
            "last_critic_ev": float(self._last_critic_ev),
            "eval_ema_steps": int(self._eval_ema_steps),
            "edm2_step": int(self._edm2_step),
            "actor_pion_inited": bool(self._actor_pion_inited),
            "critic_pion_inited": bool(self._critic_pion_inited),
            "actor_gpa_synced_after_warmup": bool(self._actor_gpa_synced_after_warmup),
            "cstar_opp": float(self._cstar_opp),
            "ema_cstar_opp_cov": float(self._ema_cstar_opp_cov),
            "ema_cstar_opp_var": float(self._ema_cstar_opp_var),
            "ema_cstar_opp_inited": bool(self._ema_cstar_opp_inited),
        }
        if self._u4_seat_prof_id is not None:
            out["u4_seat_prof_id"] = [a.astype(np.int32).tolist() for a in self._u4_seat_prof_id]
        if (
            self._use_vr2_by_profile
            and (self._vr2_G_k is not None)
            and (self._vr2_b_k is not None)
            and (self._vr2_n_k is not None)
            and (self._vr2_w_lag_k is not None)
            and (self._vr2_has_k is not None)
        ):
            out["aivat_G_k"] = self._vr2_G_k.tolist()
            out["aivat_b_k"] = self._vr2_b_k.tolist()
            out["aivat_n_k"] = self._vr2_n_k.tolist()
            out["aivat_w_k"] = self._vr2_w_lag_k.tolist()
            out["aivat_has_k"] = [bool(x) for x in self._vr2_has_k.tolist()]
        if self._seat_opp_slot is not None:
            out["seat_opp_slot"] = [
                np.where(sos <= -2, int(self._cohort_palette[c][0]), sos).astype(np.int32).tolist()
                for c, sos in enumerate(self._seat_opp_slot)
            ]
        if self._init_dw1_np is not None:
            out["init_dw1_w"] = self._init_dw1_np.tolist()
        if self._init_dw2_np is not None:
            out["init_dw2_w"] = self._init_dw2_np.tolist()
        if self._actor_nap_init_norms is not None:
            out["actor_nap_init_norms"] = {
                k: float(v)
                for k, v in self._actor_nap_init_norms.items()
                if not str(k).startswith("_") and jnp.asarray(v).ndim == 0
            }
        if self._privq_nap_init_norms is not None:
            out["privq_nap_init_norms"] = {
                k: float(v)
                for k, v in self._privq_nap_init_norms.items()
                if not str(k).startswith("_") and jnp.asarray(v).ndim == 0
            }
        if self._vr2_estimator is not None:
            out.update(self._vr2_estimator.export_state())
        if self._opd_buffer is not None:
            out["opd_buffer_state"] = self._opd_buffer.export_state()
        if self._use_single_interv and len(self._si_state) == self.rl_cfg.num_cohorts:
            out["si_state"] = [
                {
                    "a_cum": _si_f32_to_json(st.a_cum),
                    "log_b_cum": _si_f32_to_json(st.log_b_cum),
                    "a_start": _si_f32_to_json(st.a_start),
                    "log_b_seg": _si_f32_to_json(st.log_b_seg),
                    "cat_k": np.asarray(st.cat_k, dtype=np.int32).tolist(),
                    "intervened": [bool(x) for x in np.asarray(st.intervened, np.bool_).tolist()],
                    "seg_spent_at_start": [
                        bool(x) for x in np.asarray(st.seg_spent_at_start, np.bool_).tolist()
                    ],
                }
                for st in self._si_state
            ]
            out["si_pending_term_done"] = [
                [bool(x) for x in np.asarray(td, np.bool_).tolist()]
                for td in self._si_pending_term_done
            ]
        return out
