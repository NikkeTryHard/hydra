"""Final hard-root action selection and per-cohort action selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8._runtime import paired_crn_se_vs_prior_np
from hydra3_v8.search.common import (
    V8SearchConfig,
    _validate_anti_gridlock_params,
    derive_anti_gridlock_root_seed,
)
from hydra3_v8.search.halving import (
    _cfg_anti_gridlock_active,
    _cfg_want_b2_danger,
    _cfg_want_q_opps,
    _pack_search_select_batch,
)
from hydra3_v8.search.selection import (
    _cpp_search_select_enabled,
    select_v8_final_action_with_anti_gridlock,
    select_v8_search_action,
)


class _FinalSelectMixin:
    def _select_hard_roots_final(
        self,
        *,
        n_hard: int,
        h_cands: list[np.ndarray],
        h_lps: list[np.ndarray],
        q_acc: list[np.ndarray],
        weights: np.ndarray,
        q_opps_acc: list[np.ndarray] | None,
        eff_cfgs: Sequence[V8SearchConfig],
        eff_job_ids: Sequence[int],
        eff_seeds: Sequence[int],
        root_copy_ids: np.ndarray,
        resolved_seats: np.ndarray | None,
        resolved_steps: np.ndarray | None,
        cv_bank_mean: Sequence[np.ndarray | None] | None,
        cv_sel: Sequence[np.ndarray | None] | None,
        eval_surv: list[np.ndarray],
        surv: list[np.ndarray],
        k_used: list[int],
        sched_adaptive_k: bool,
    ) -> list[int | None]:
        selected: list[int | None] = [None] * n_hard
        if _cpp_search_select_enabled(self.mext, "select_final_actions_batch_f64"):
            surv_fin = eval_surv if sched_adaptive_k else surv
            fin_groups: dict[tuple[float, float, float, float, float, bool, bool], list[int]] = {}
            for g in range(n_hard):
                cfg_g = eff_cfgs[g]
                tel_g = self._telemetry_for_job(eff_job_ids[g])
                ku = k_used[g]
                wg = weights[g, :ku]
                if ku <= 0 or float(np.sum(wg)) <= 0.0:
                    tel_g.world_fallback_roots += 1
                    continue
                if _cfg_anti_gridlock_active(cfg_g):
                    mp_tau_g, mp_leak_g, mg_tau_g, eps_g = _validate_anti_gridlock_params(
                        mp_pikl_tau=float(getattr(cfg_g, "mp_pikl_tau", 0.0)),
                        mp_pikl_leak_weight=float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0)),
                        margin_gate_tau_m=float(getattr(cfg_g, "margin_gate_tau_m", -1.0)),
                        ggse_eps=float(getattr(cfg_g, "ggse_eps", 0.0)),
                    )
                    mp_det_g = bool(getattr(cfg_g, "mp_pikl_deterministic", False))
                else:
                    mp_tau_g, mp_leak_g, mg_tau_g, eps_g, mp_det_g = 0.0, 0.0, -1.0, 0.0, False
                has_cv = (
                    cv_bank_mean is not None
                    and cv_sel is not None
                    and cv_bank_mean[g] is not None
                    and cv_sel[g] is not None
                )
                f_key = (
                    float(cfg_g.tau),
                    mp_tau_g,
                    mp_leak_g,
                    mg_tau_g,
                    eps_g,
                    mp_det_g,
                    bool(has_cv),
                )
                fin_groups.setdefault(f_key, []).append(g)
            cfg_nt = max(0, int(getattr(self.cfg, "num_threads", 0)))
            for (
                tau_k,
                mp_tau_k,
                mp_leak_k,
                mg_tau_k,
                eps_k,
                mp_det_k,
                has_cv_k,
            ), g_list in fin_groups.items():
                need_q_k = (mp_leak_k > 0.0) or (mg_tau_k >= 0.0)
                ku_list = [int(k_used[g]) for g in g_list]
                k_max = max(ku_list)
                log_pi_b, q_b, w_b, surv_b, cnt_b, ku_b, qo_b, cvm_b, cvw_b = (
                    _pack_search_select_batch(
                        g_list,
                        h_lps,
                        q_acc,
                        weights,
                        surv_fin,
                        ku_list,
                        k_max,
                        q_opps_acc=q_opps_acc if need_q_k else None,
                        cv_bank_mean=cv_bank_mean if has_cv_k else None,
                        cv_sel=cv_sel if has_cv_k else None,
                    )
                )
                need_seeds = (mp_tau_k > 0.0 and (not mp_det_k)) or (
                    mp_tau_k == 0.0 and eps_k > 0.0
                )
                root_seeds_b: np.ndarray | None = None
                if need_seeds:
                    root_seeds_b = np.array(
                        [
                            derive_anti_gridlock_root_seed(
                                int(eff_seeds[g]),
                                int(root_copy_ids[g]),
                                int(resolved_seats[g]) if resolved_seats is not None else 0,
                                int(resolved_steps[g]) if resolved_steps is not None else 0,
                            )
                            for g in g_list
                        ],
                        dtype=np.uint64,
                    )
                eff_nt = 1 if len(g_list) <= 256 else cfg_nt
                res_cpp = self.mext.select_final_actions_batch_f64(
                    log_pi_b,
                    q_b,
                    w_b,
                    surv_b,
                    cnt_b,
                    ku_b,
                    q_opps_acc=qo_b,
                    cv_mean=cvm_b,
                    cv_worlds=cvw_b,
                    root_seeds=root_seeds_b,
                    tau=tau_k,
                    prior_kl_floor=0.0,
                    mp_pikl_tau=mp_tau_k,
                    mp_pikl_leak_weight=mp_leak_k,
                    margin_gate_tau_m=mg_tau_k,
                    ggse_eps=eps_k,
                    mp_pikl_deterministic=mp_det_k,
                    num_threads=eff_nt,
                )
                self._cpp_final_select_batch_calls += 1
                pos_arr = np.asarray(res_cpp["chosen_cand_pos"], dtype=np.int32)
                ess_arr = np.asarray(res_cpp["ess_ratio"], dtype=np.float64)
                jen_arr = np.asarray(res_cpp["jensen_gap"], dtype=np.float64)
                se_arr = np.asarray(res_cpp["crn_se"], dtype=np.float64)
                kl_arr = np.asarray(res_cpp["kl_div"], dtype=np.float64)
                lk_arr = np.asarray(res_cpp["chosen_leakage"], dtype=np.float64)
                blk_arr = np.asarray(res_cpp["margin_blocked"], dtype=np.uint8)
                flp_arr = np.asarray(res_cpp["stoch_flipped"], dtype=np.uint8)
                for i, g in enumerate(g_list):
                    tel_g = self._telemetry_for_job(eff_job_ids[g])
                    best_g = int(pos_arr[i])
                    if best_g < 0:
                        tel_g.world_fallback_roots += 1
                        continue
                    if mp_tau_k > 0.0:
                        tel_g.mp_pikl_roots += 1
                        tel_g.mp_pikl_kl_sum += float(kl_arr[i])
                        tel_g.mp_pikl_leak_sum += float(lk_arr[i])
                        if int(flp_arr[i]):
                            tel_g.mp_pikl_stoch_flips += 1
                    elif mg_tau_k >= 0.0:
                        tel_g.margin_gate_roots += 1
                        if int(blk_arr[i]):
                            tel_g.margin_gate_blocks += 1
                        if int(flp_arr[i]):
                            tel_g.margin_gate_stoch_flips += 1
                    elif eps_k > 0.0:
                        tel_g.ggse_roots += 1
                        if int(flp_arr[i]):
                            tel_g.ggse_stoch_flips += 1
                    selected[g] = int(h_cands[g][best_g])
                    tel_g.ess_ratio_sum += float(ess_arr[i])
                    tel_g.jensen_gap_sum += float(jen_arr[i])
                    tel_g.crn_se_sum += float(se_arr[i])
                    tel_g.adaptive_k_worlds_used_sum += ku_list[i]
            return selected

        for g in range(n_hard):
            cfg_g = eff_cfgs[g]
            tel_g = self._telemetry_for_job(eff_job_ids[g])
            ku = k_used[g]
            wg = weights[g, :ku]
            if ku <= 0 or float(np.sum(wg)) <= 0.0:
                tel_g.world_fallback_roots += 1
                continue
            s_fin = eval_surv[g] if sched_adaptive_k else surv[g]
            cvm_g = None if cv_bank_mean is None else cv_bank_mean[g]
            cvs_g = None if cv_sel is None else cv_sel[g]
            anti_gl_g = _cfg_anti_gridlock_active(cfg_g)
            if not anti_gl_g:
                if cvm_g is not None and cvs_g is not None:
                    dec = select_v8_search_action(
                        h_lps[g][s_fin],
                        q_acc[g][s_fin, :ku],
                        wg,
                        cfg_g.tau,
                        ctrl_bank_mean=cvm_g[s_fin],
                        ctrl_worlds=cvs_g[s_fin, :ku],
                    )
                    best_g = int(s_fin[dec.best_m])
                    se_g = paired_crn_se_vs_prior_np(
                        q_acc[g][:, :ku],
                        best_g,
                        wg,
                        ctrl_worlds_g=cvs_g[:, :ku],
                    )
                else:
                    dec = select_v8_search_action(
                        h_lps[g][s_fin], q_acc[g][s_fin, :ku], wg, cfg_g.tau
                    )
                    best_g = int(s_fin[dec.best_m])
                    se_g = paired_crn_se_vs_prior_np(q_acc[g][:, :ku], best_g, wg)
            else:
                mp_pikl_tau_g = float(getattr(cfg_g, "mp_pikl_tau", 0.0))
                mp_pikl_leak_g = float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0))
                mg_tau_m_g = float(getattr(cfg_g, "margin_gate_tau_m", -1.0))
                ggse_eps_g = float(getattr(cfg_g, "ggse_eps", 0.0))
                inc_matches = np.flatnonzero(s_fin == 0)
                inc_local = int(inc_matches[0]) if inc_matches.size > 0 else None
                seat_g = int(resolved_seats[g]) if resolved_seats is not None else 0
                step_g = int(resolved_steps[g]) if resolved_steps is not None else 0
                mp_pikl_det = bool(getattr(cfg_g, "mp_pikl_deterministic", False))
                root_seed_g: int | None = (
                    None
                    if (mp_pikl_det and mp_pikl_tau_g > 0.0)
                    else derive_anti_gridlock_root_seed(
                        int(eff_seeds[g]), int(root_copy_ids[g]), seat_g, step_g
                    )
                )
                q_opps_w_g = (
                    None
                    if (not _cfg_want_q_opps(cfg_g) or q_opps_acc is None)
                    else q_opps_acc[g][:, s_fin, :ku]
                )
                sel_ag = select_v8_final_action_with_anti_gridlock(
                    h_lps[g][s_fin],
                    q_acc[g][s_fin, :ku],
                    wg,
                    cfg_g.tau,
                    q_opps_worlds=q_opps_w_g,
                    incumbent_idx=inc_local,
                    mp_pikl_tau=mp_pikl_tau_g,
                    mp_pikl_leak_weight=mp_pikl_leak_g,
                    margin_gate_tau_m=mg_tau_m_g,
                    ggse_eps=ggse_eps_g,
                    root_seed=root_seed_g,
                    ctrl_bank_mean=None if cvm_g is None else cvm_g[s_fin],
                    ctrl_worlds=None if cvs_g is None else cvs_g[s_fin, :ku],
                )
                dec = sel_ag.decision
                best_g = int(s_fin[sel_ag.chosen_m])
                se_g = (
                    paired_crn_se_vs_prior_np(
                        q_acc[g][:, :ku],
                        best_g,
                        wg,
                        ctrl_worlds_g=cvs_g[:, :ku],
                    )
                    if cvs_g is not None
                    else paired_crn_se_vs_prior_np(q_acc[g][:, :ku], best_g, wg)
                )
                if sel_ag.mode == "mp_pikl":
                    tel_g.mp_pikl_roots += 1
                    tel_g.mp_pikl_kl_sum += sel_ag.kl_div
                    tel_g.mp_pikl_leak_sum += sel_ag.chosen_leakage
                    if sel_ag.stoch_flipped:
                        tel_g.mp_pikl_stoch_flips += 1
                elif sel_ag.mode == "margin_gate":
                    tel_g.margin_gate_roots += 1
                    if sel_ag.margin_gate_blocked:
                        tel_g.margin_gate_blocks += 1
                    if sel_ag.stoch_flipped:
                        tel_g.margin_gate_stoch_flips += 1
                elif sel_ag.mode == "ggse":
                    tel_g.ggse_roots += 1
                    if sel_ag.stoch_flipped:
                        tel_g.ggse_stoch_flips += 1
            selected[g] = int(h_cands[g][best_g])
            tel_g.ess_ratio_sum += dec.ess_ratio
            tel_g.jensen_gap_sum += dec.jensen_gap
            tel_g.crn_se_sum += se_g
            tel_g.adaptive_k_worlds_used_sum += ku
        return selected

    def select_cohort_actions(self, cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        """Select Hero actions for one `ExtEvalPool` cohort tick via God-Equation search."""
        n_hero = int(prep.get("n_hero", 0))
        if n_hero <= 0:
            return np.zeros((0,), dtype=np.int32)
        tok = np.asarray(prep["hero_tok_pad128_u16"])
        lc_f = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
        if n_hero < lc_f.shape[0]:
            lc_f[n_hero:] = 1
        t_ext = np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
        c_feat = np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
        fwd = self.root_actor_fn(
            tok,
            np.asarray(prep["hero_events_u32"]),
            np.asarray(prep["hero_event_lens"], dtype=np.int32),
            np.asarray(prep["hero_desc_bk"]),
            lc_f,
            t_ext,
            c_feat,
        )
        want_b2d = _cfg_want_b2_danger(self._cfg_for_vc(cohort_idx))
        fetch_keys = (
            ("action_logits", "b1_probs", "b2_wait_probs", "b2_danger_probs")
            if want_b2d
            else ("action_logits", "b1_probs", "b2_wait_probs")
        )
        fetch = {k: fwd[k] for k in fetch_keys if k in fwd}
        if self.sharding is None:
            host = fetch
        else:
            import jax

            host = jax.device_get(fetch)
        logits = np.asarray(host["action_logits"], dtype=np.float32)[:n_hero]
        b1_all = (
            np.asarray(host["b1_probs"], dtype=np.float32)[:n_hero] if "b1_probs" in host else None
        )
        b2_w_all = (
            np.asarray(host["b2_wait_probs"], dtype=np.float32)[:n_hero]
            if "b2_wait_probs" in host
            else None
        )
        b2_d_all = (
            np.asarray(host["b2_danger_probs"], dtype=np.float32)[:n_hero]
            if "b2_danger_probs" in host
            else None
        )
        enc_full = fwd.get("encoded")

        ev_lens_h = np.asarray(prep["hero_event_lens"], dtype=np.int32)
        chosen, bundle = self._prepare_cohort_hard_roots(
            cohort_idx,
            n_hero,
            tok[:n_hero],
            np.asarray(prep["hero_desc_bk"])[:n_hero],
            lc_f[:n_hero],
            logits,
            b1_all,
            b2_w_all,
            b2_d_all,
            enc_full,
            enc_row_offset=0,
            event_lens_h=ev_lens_h[:n_hero],
        )
        if bundle is None:
            return chosen

        n_b = len(bundle["h_cands"])
        b_jid = int(bundle.get("job_id", 0))
        b_cfg = bundle.get("job_cfg", self.cfg)
        b_seed = int(bundle.get("job_seed", int(b_cfg.seed)))
        s2_ctx = bundle.get("rank_cube_stage2_ctx")
        s2_slices = [(0, n_b, s2_ctx)] if s2_ctx is not None else None
        selected = self._run_hard_roots_rollouts_and_select(
            bundle["sb_list"],
            bundle["aids"],
            bundle["h_cands"],
            bundle["h_lps"],
            bundle["worlds"],
            bundle["wv"],
            bundle["weights"],
            bundle["is_s4w_hard"],
            bundle["copy_ids"],
            desc_hard=bundle["desc_hard"],
            rank_cube_stage2_slices=s2_slices,
            cv_bank_mean=bundle.get("cv_bank_mean"),
            cv_sel=bundle.get("cv_sel"),
            hero_seats=bundle.get("hero_seats"),
            root_steps=bundle.get("root_steps"),
            root_job_ids=[b_jid] * n_b,
            root_cfgs=[b_cfg] * n_b,
            root_seeds=[b_seed] * n_b,
        )
        tel_c = self._telemetry_for_job(b_jid)
        h_slots = bundle["h_slots"]
        for g, best_slot in enumerate(selected):
            if best_slot is None:
                continue
            si = int(h_slots[g])
            if best_slot != int(chosen[si]):
                tel_c.search_overrides += 1
            chosen[si] = best_slot
        return chosen
