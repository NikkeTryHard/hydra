"""Trainer state restore mixin."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..single_interv import (
    TableExplorationState,
    init_table_exploration_state,
)
from .constants_sampling import (
    _si_json_to_f32,
)


class _StateRestoreMixin:
    def restore_trainer_state(self, data: dict[str, Any]) -> None:
        """Restore trainer scalar/EMA/league counters from a `resume_bundle` JSON."""
        self.actor_opt_steps = int(data.get("actor_opt_steps", self.actor_opt_steps))
        self.critic_opt_steps = int(data.get("critic_opt_steps", self.critic_opt_steps))
        self.tv_opt_steps = int(data.get("tv_opt_steps", self.tv_opt_steps))
        if "kl_rollback_count" in data:
            self.kl_rollback_count = max(0, int(data["kl_rollback_count"]))
        if "consecutive_kl_rollbacks" in data:
            self._consecutive_kl_rollbacks = max(0, int(data["consecutive_kl_rollbacks"]))
        if "actor_lr_rollback_mult" in data:
            rb_mult = float(data["actor_lr_rollback_mult"])
            if np.isfinite(rb_mult) and 0.0 < rb_mult <= 1.0:
                self._actor_lr_rollback_mult = rb_mult
        self.total_fork_pairs = int(data.get("total_fork_pairs", self.total_fork_pairs))
        self.total_decisions = int(data.get("total_decisions", self.total_decisions))
        self.hanchans_total = int(data.get("hanchans_total", self.hanchans_total))
        self.kyokus_total = int(data.get("kyokus_total", self.kyokus_total))
        if "cstar_cat" in data and len(data["cstar_cat"]) == 4:
            self._cstar_cat_np = np.asarray(data["cstar_cat"], dtype=np.float32)
        if "ema_cstar_num" in data and len(data["ema_cstar_num"]) == 4:
            self._ema_cstar_num = np.asarray(data["ema_cstar_num"], dtype=np.float64)
        if "ema_cstar_den" in data and len(data["ema_cstar_den"]) == 4:
            self._ema_cstar_den = np.asarray(data["ema_cstar_den"], dtype=np.float64)
        if "ema_cstar_has" in data and len(data["ema_cstar_has"]) == 4:
            self._ema_cstar_has = np.asarray(data["ema_cstar_has"], dtype=np.bool_)
        else:
            self._ema_cstar_has = self._ema_cstar_den > 1.0e-12
        self._ema_cstar_inited = bool(np.any(self._ema_cstar_has))
        if "crn_loo_beta_lag" in data:
            self._crn_loo_beta_lag = float(np.clip(float(data["crn_loo_beta_lag"]), -3.0, 1.0))
        if "ema_crn_num" in data:
            self._ema_crn_num = float(data["ema_crn_num"])
        if "ema_crn_den" in data:
            self._ema_crn_den = float(data["ema_crn_den"])
        self._ema_crn_inited = bool(data.get("ema_crn_inited", self._ema_crn_den > 1.0e-8))
        if "cohort_palette" in data and len(data["cohort_palette"]) == self.rl_cfg.num_cohorts:
            restored_pal: list[tuple[int, int, int]] = []
            for p_raw in data["cohort_palette"]:
                p_list = [int(x) for x in p_raw]
                while len(p_list) < 3:
                    p_list.append(p_list[0] if p_list else 0)
                restored_pal.append((p_list[0], p_list[1], p_list[2]))
            self._cohort_palette = restored_pal
            self._cohort_cur_opp_slot = [int(p[0]) for p in self._cohort_palette]
            self._cohort_slot_restored = True
            if (
                "cohort_palette_probs" in data
                and len(data["cohort_palette_probs"]) == self.rl_cfg.num_cohorts
            ):
                restored_pp: list[tuple[float, float, float]] = []
                for q_raw in data["cohort_palette_probs"]:
                    q_list = [max(0.0, float(x)) for x in q_raw[:3]]
                    while len(q_list) < 3:
                        q_list.append(0.0)
                    qs = float(sum(q_list))
                    if qs > 0.0:
                        restored_pp.append((q_list[0] / qs, q_list[1] / qs, q_list[2] / qs))
                    else:
                        restored_pp.append((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
                self._cohort_palette_probs = restored_pp
                self._cohort_palette_probs_restored = True
            else:
                self._cohort_palette_probs = [
                    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) for _ in range(self.rl_cfg.num_cohorts)
                ]
                self._cohort_palette_probs_restored = False
        elif (
            "cohort_cur_opp_slot" in data
            and len(data["cohort_cur_opp_slot"]) == self.rl_cfg.num_cohorts
        ):
            self._cohort_cur_opp_slot = [int(x) for x in data["cohort_cur_opp_slot"]]
            self._cohort_palette = [(s, s, s) for s in self._cohort_cur_opp_slot]
            self._cohort_palette_probs = [(1.0, 0.0, 0.0) for _ in range(self.rl_cfg.num_cohorts)]
            self._cohort_palette_probs_restored = False
            self._cohort_slot_restored = True
        Bc_r = self.rl_cfg.batch_per_cohort
        if "seat_opp_slot" in data and len(data["seat_opp_slot"]) == self.rl_cfg.num_cohorts:
            sos_list = [np.asarray(a, dtype=np.int32) for a in data["seat_opp_slot"]]
            if all(a.shape == (Bc_r, 4) for a in sos_list):
                self._seat_opp_slot = sos_list
                self._seat_hero_mask = [a == -1 for a in sos_list]
                self._seat_repl_hero_mask = None
                self._seat_repl_opp_slot = None
                self._seat_repl_minor_u8 = None
                self._seat_minor_u8 = None
                self._seat_repl_sig = []
        elif "table_opp_slot" in data and len(data["table_opp_slot"]) == self.rl_cfg.num_cohorts:
            tos_list = [np.asarray(a, dtype=np.int32) for a in data["table_opp_slot"]]
            hm_raw = data.get("seat_hero_mask")
            if (
                hm_raw is not None
                and len(hm_raw) == self.rl_cfg.num_cohorts
                and all(np.asarray(h).shape == (Bc_r, 4) for h in hm_raw)
                and all(t.shape == (Bc_r,) for t in tos_list)
            ):
                hm_list = [np.asarray(h, dtype=np.bool_) for h in hm_raw]
                self._seat_hero_mask = hm_list
                self._seat_opp_slot = [
                    np.where(h, np.int32(-1), t[:, None]).astype(np.int32)
                    for h, t in zip(hm_list, tos_list)
                ]
                self._seat_repl_hero_mask = None
                self._seat_repl_opp_slot = None
                self._seat_repl_minor_u8 = None
                self._seat_minor_u8 = None
                self._seat_repl_sig = []
        if (
            "cohort_last_rot_gen" in data
            and len(data["cohort_last_rot_gen"]) == self.rl_cfg.num_cohorts
        ):
            self._cohort_last_rot_gen = [int(x) for x in data["cohort_last_rot_gen"]]
        if "league_was_active" in data:
            self._league_was_active = bool(data["league_was_active"])
        elif self._cohort_slot_restored:
            rot_g = max(0, int(self.rl_cfg.league_rotate_gens))
            init_rot = [
                1 - (c * rot_g) // max(1, self.rl_cfg.num_cohorts)
                for c in range(self.rl_cfg.num_cohorts)
            ]
            self._league_was_active = any(any(s != 0 for s in p) for p in self._cohort_palette) or (
                self._cohort_last_rot_gen != init_rot
            )
        self._league_mid_hanchan_scrambles = int(data.get("league_mid_hanchan_scrambles", 0))
        self._last_kl_ref_gen = int(data.get("last_kl_ref_gen", self._last_kl_ref_gen))
        self._last_critic_ev = float(data.get("last_critic_ev", self._last_critic_ev))
        self._eval_ema_steps = int(
            data.get(
                "eval_ema_steps",
                self.actor_opt_steps if self._actor_eval_ema is not None else self._eval_ema_steps,
            )
        )
        self._edm2_step = int(data.get("edm2_step", self._edm2_step))
        self._actor_pion_inited = bool(data.get("actor_pion_inited", False))
        self._critic_pion_inited = bool(data.get("critic_pion_inited", False))
        if "actor_gpa_synced_after_warmup" in data:
            self._actor_gpa_synced_after_warmup = bool(data["actor_gpa_synced_after_warmup"])
        if "cstar_opp" in data:
            self._cstar_opp = float(np.clip(float(data["cstar_opp"]), 0.0, 1.0))
        if "ema_cstar_opp_cov" in data:
            self._ema_cstar_opp_cov = float(data["ema_cstar_opp_cov"])
        if "ema_cstar_opp_var" in data:
            self._ema_cstar_opp_var = float(data["ema_cstar_opp_var"])
        self._ema_cstar_opp_inited = bool(
            data.get("ema_cstar_opp_inited", self._ema_cstar_opp_var > 1.0e-12)
        )
        if (
            self._use_multi_utility
            and ("u4_seat_prof_id" in data)
            and len(data["u4_seat_prof_id"]) == self.rl_cfg.num_cohorts
        ):
            prof_list = [np.asarray(a, dtype=np.int32) for a in data["u4_seat_prof_id"]]
            if all(a.shape == (Bc_r, 4) for a in prof_list):
                self._u4_seat_prof_id = [
                    np.clip(a, 0, max(self._mu_k - 1, 0)).astype(np.int32, copy=False)
                    for a in prof_list
                ]
        if self._use_vr2_by_profile and (self._vr2_G_k is not None):
            k_p = self._mu_k
            d_vp = self._vr2_dim
            if "aivat_G_k" in data:
                gk = np.asarray(data["aivat_G_k"], dtype=np.float64)
                if gk.shape == (k_p, d_vp, d_vp):
                    self._vr2_G_k = gk.copy()
            if "aivat_b_k" in data:
                bk = np.asarray(data["aivat_b_k"], dtype=np.float64)
                if bk.shape == (k_p, d_vp):
                    self._vr2_b_k = bk.copy()
            if "aivat_n_k" in data:
                nk = np.asarray(data["aivat_n_k"], dtype=np.float64)
                if nk.shape == (k_p,):
                    self._vr2_n_k = nk.copy()
            if "aivat_w_k" in data:
                wk = np.asarray(data["aivat_w_k"], dtype=np.float32)
                if wk.shape == (k_p, d_vp):
                    self._vr2_w_lag_k = wk.copy()
            if "aivat_has_k" in data:
                hk = np.asarray(data["aivat_has_k"], dtype=np.bool_)
                if hk.shape == (k_p,):
                    self._vr2_has_k = hk.copy()
        if "init_dw1_w" in data and data["init_dw1_w"] is not None:
            w1 = np.ascontiguousarray(np.asarray(data["init_dw1_w"], dtype=np.float32))
            self._init_dw1_np = w1
            self._init_dw1_d = jax.device_put(jnp.asarray(w1, dtype=jnp.float32), self._sharding)
        if "init_dw2_w" in data and data["init_dw2_w"] is not None:
            w2 = np.ascontiguousarray(np.asarray(data["init_dw2_w"], dtype=np.float32))
            self._init_dw2_np = w2
            self._init_dw2_d = jax.device_put(jnp.asarray(w2, dtype=jnp.float32), self._sharding)
        raw_actor_nap = data.get("actor_nap_init_norms")
        if isinstance(raw_actor_nap, dict) and raw_actor_nap:
            self.set_nap_init_norms(actor_norms=raw_actor_nap, force=True)
        raw_privq_nap = data.get("privq_nap_init_norms")
        if isinstance(raw_privq_nap, dict) and raw_privq_nap:
            self.set_nap_init_norms(privq_norms=raw_privq_nap, force=True)
        if self._vr2_estimator is not None:
            self._vr2_estimator.restore_state(data)
        if self._opd_buffer is not None and isinstance(data.get("opd_buffer_state"), dict):
            self._opd_buffer.restore_state(data["opd_buffer_state"])
        if self._use_single_interv:
            raw_si = data.get("si_state")
            if isinstance(raw_si, list) and len(raw_si) == self.rl_cfg.num_cohorts:
                restored_si: list[TableExplorationState] = []
                valid_si = True
                for item in raw_si:
                    if not isinstance(item, dict):
                        valid_si = False
                        break
                    try:
                        cat_k_arr = np.asarray(item["cat_k"], dtype=np.int32)
                        intv_arr = np.asarray(item["intervened"], dtype=np.bool_)
                        spent_arr = np.asarray(item["seg_spent_at_start"], dtype=np.bool_)
                        if (
                            cat_k_arr.shape != (Bc_r, 4)
                            or intv_arr.shape != (Bc_r,)
                            or spent_arr.shape != (Bc_r,)
                        ):
                            valid_si = False
                            break
                        st_c = TableExplorationState(
                            a_cum=jax.device_put(
                                _si_json_to_f32(item["a_cum"], Bc_r), self._sharding
                            ),
                            log_b_cum=jax.device_put(
                                _si_json_to_f32(item["log_b_cum"], Bc_r), self._sharding
                            ),
                            a_start=jax.device_put(
                                _si_json_to_f32(item["a_start"], Bc_r), self._sharding
                            ),
                            log_b_seg=jax.device_put(
                                _si_json_to_f32(item["log_b_seg"], Bc_r), self._sharding
                            ),
                            cat_k=jax.device_put(cat_k_arr, self._sharding),
                            intervened=jax.device_put(intv_arr, self._sharding),
                            seg_spent_at_start=jax.device_put(spent_arr, self._sharding),
                        )
                        restored_si.append(st_c)
                    except (KeyError, TypeError, ValueError):
                        valid_si = False
                        break
                if valid_si and len(restored_si) == self.rl_cfg.num_cohorts:
                    self._si_state = restored_si
            raw_ptd = data.get("si_pending_term_done")
            if isinstance(raw_ptd, list) and len(raw_ptd) == self.rl_cfg.num_cohorts:
                ptd_arrs = [np.asarray(a, dtype=np.bool_) for a in raw_ptd]
                if all(a.shape == (Bc_r,) for a in ptd_arrs):
                    self._si_pending_term_done = [a.copy() for a in ptd_arrs]

    def reset_single_interv_state(self) -> None:
        """Reset physical-table single-intervention state to fresh East-1 hanchans.

        Call immediately after `restore_trainer_state(...)` whenever the C++ `MahCuTpuPool`
        was freshly constructed/reset (such as after preemption/process restart) so stale
        mid-hanchan `a_cum`/`intervened`/`pending_term_done` cannot desync from East-1 tables.
        """
        if not self._use_single_interv:
            return
        Bc = self.rl_cfg.batch_per_cohort
        C = self.rl_cfg.num_cohorts
        self._si_state = [
            jax.tree.map(
                lambda a: jax.device_put(a, self._sharding),
                init_table_exploration_state(Bc),
            )
            for _ in range(C)
        ]
        self._si_pending_term_done = [np.zeros((Bc,), dtype=np.bool_) for _ in range(C)]
